"""Build V6 from original recovery ZIP and the two V5 archives. No inferred ground truth."""
import argparse, csv, hashlib, io, json, random, zipfile
from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
import numpy as np
from PIL import Image
import cv2

def sha(b):return hashlib.sha256(b).hexdigest()
def read_rows(z,n):return list(csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))))
def write_rows(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def mask(b):return np.asarray(Image.open(io.BytesIO(b)).convert('L'))>127
def rle(r):
    c=np.asarray(r['counts'],dtype=np.int64);h,w=r['size'];assert (c>=0).all() and c.sum()==h*w
    return np.repeat(np.arange(len(c))%2,c).reshape((h,w),order='F').astype(bool)
def weak_target(rgb,pos):
    # Catalog-only negative heuristic: bright nearly white, outside expanded box of all non-white pixels.
    # Never label an unannotated area within the product extent as negative.
    h,w=pos.shape; bright=(rgb.min(2)>=242)&((rgb.max(2).astype(int)-rgb.min(2))<=12)
    nonwhite=(~bright)|pos
    y,x=np.where(nonwhite); t=np.full((h,w),255,np.uint8)
    if len(x):
        margin=max(12,round(.04*max(h,w)));x0=max(0,x.min()-margin);x1=min(w,x.max()+margin+1);y0=max(0,y.min()-margin);y1=min(h,y.max()+margin+1)
        outside=np.ones((h,w),bool);outside[y0:y1,x0:x1]=False
        t[outside&bright]=0
    t[pos]=1
    return t

def build(dataset, reports, out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    for sub in ['images','targets','benchmark/images','benchmark/masks']:(out/sub).mkdir(parents=True)
    ds=zipfile.ZipFile(dataset); name=next(n for n in ds.namelist() if n.endswith('/manifest.csv')); prefix=name.rsplit('/',1)[0]+'/'
    rows=read_rows(ds,name); by={r['local_image']:r for r in rows}; assert len(by)==len(rows)
    groups=defaultdict(set); hashes=Counter(r['sha256'] for r in rows)
    for r in rows:groups[r['product_group']].add(r['split'])
    candidates=defaultdict(list); used_groups=set(); total=0
    for report in reports:
        with zipfile.ZipFile(report) as z:
            ix=json.loads(z.read('candidate_index.json')); coco=json.loads(z.read('screened_neutral_coco_rle.json')); ci={a['candidate_id']:a for a in coco['annotations']}; im={a['id']:a for a in coco['images']}; cats={a['id']:a['name'] for a in coco['categories']}
            for a in ix:
                if a['neutral_class']!='temple':continue
                r=by[a['image']]; assert r['split']=='train' and len(groups[r['product_group']])==1 and hashes[r['sha256']]==1 and r['product_group']==a['product_group']
                ann=ci[a['candidate_id']];assert cats[ann['category_id']]=='temple'; image=im[ann['image_id']];assert image['file_name']==a['image'] and image['sha256']==r['sha256']
                b=z.read(a['mask_file']);assert sha(b)==a['mask_sha256'];m=mask(b);assert np.array_equal(m,rle(ann['segmentation'])) and m.any() and int(m.sum())==ann['area']
                candidates[a['image']].append(m);used_groups.add(r['product_group']);total+=1
    assert total==146 and len(candidates)==77
    rng=random.Random(42); proxy=set()
    for cat in ('eyeglasses','sunglasses'):
        gs=sorted({by[p]['product_group'] for p in candidates if by[p]['category']==cat});rng.shuffle(gs);proxy.update(gs[:4])
    train=[]
    for p,ms in sorted(candidates.items()):
        r=by[p]; b=ds.read(prefix+p);assert sha(b)==r['sha256']; rgb=np.asarray(Image.open(io.BytesIO(b)).convert('RGB')); pos=np.logical_or.reduce(ms);assert rgb.shape[:2]==pos.shape
        t=weak_target(rgb,pos);assert (t==1).any(); id=r['image_id']; ip=f'images/{id}.jpg'; tp=f'targets/{id}.png';(out/ip).write_bytes(b);Image.fromarray(t).save(out/tp)
        train.append(dict(image_id=id,image=ip,target=tp,source_image=p,image_sha256=sha(b),target_sha256=sha((out/tp).read_bytes()),product_group=r['product_group'],category=r['category'],view_index=r['view_index'],split='proxy_val' if r['product_group'] in proxy else 'train',instances=len(ms),positive_pixels=int((t==1).sum()),weak_negative_pixels=int((t==0).sum()),unknown_pixels=int((t==255).sum())))
    write_rows(out/'training.csv',train)
    bench=[]
    for cat in ('eyeglasses','sunglasses'):
        eligible=defaultdict(list)
        for r in rows:
            if r['split']=='test' and r['category']==cat and r['product_group'] not in used_groups and len(groups[r['product_group']])==1 and hashes[r['sha256']]==1 and prefix+r['local_image'] in ds.namelist():eligible[r['product_group']].append(r)
        gs=sorted(g for g,v in eligible.items() if len(v)==4);rng.shuffle(gs)
        for g in gs[:5]:
            for r in sorted(eligible[g],key=lambda x:x['view_index']):
                b=ds.read(prefix+r['local_image']);assert sha(b)==r['sha256'];id=r['image_id'];ip=f'images/{id}.jpg';(out/'benchmark'/ip).write_bytes(b)
                bench.append(dict(image_id=id,image=ip,source_image=r['local_image'],image_sha256=sha(b),product_group=g,category=cat,view_index=r['view_index'],mask=f'masks/{id}.png',mask_sha256='',review_status='pending',reviewer='',evidence=''))
    assert len(bench)==40
    write_rows(out/'benchmark'/'review.csv',bench)
    assert not ({r['product_group'] for r in train}&{r['product_group'] for r in bench})
    summary={'temple_instances':total,'positive_images':len(train),'train_images':sum(r['split']=='train' for r in train),'proxy_val_images':sum(r['split']=='proxy_val' for r in train),'train_groups':len({r['product_group'] for r in train if r['split']=='train'}),'proxy_val_groups':len(proxy),'benchmark_images':len(bench),'benchmark_groups':len({r['product_group'] for r in bench}),'negative_pixels':sum(r['weak_negative_pixels'] for r in train),'positive_pixels':sum(r['positive_pixels'] for r in train),'unknown_pixels':sum(r['unknown_pixels'] for r in train),'images_without_weak_negative':sum(r['weak_negative_pixels']==0 for r in train),'verified_ground_truth_images':0,'source_dataset_license_verified':False,'by_category_split':dict(Counter(r['category']+'_'+r['split'] for r in train))}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('eye');p.add_argument('sun');p.add_argument('out');a=p.parse_args();build(a.dataset,[a.eye,a.sun],a.out)
