"""V7 inference runner; pilot and retrospective evaluation; separate user product entry point."""
from pathlib import Path
import argparse, csv, json, gc, shutil
import numpy as np, cv2, torch
from PIL import Image, ImageDraw
from engine import route, solve, fuse_product, sha, dump, read
import model62
from boundary63 import metrics
KINDS=('frames','lenses','legs')
def verify(root):
    meta=json.loads((root/'provenance.json').read_text()); rows=read(root/'pilot.csv')
    for file,key in [('v63_best.pt','v63_checkpoint_sha256'),('view_router.npz','view_router_sha256'),('pilot.csv','pilot_sha256')]:
        if sha(root/file)!=meta[key]:raise ValueError('hash mismatch '+file)
    for f,h in meta['cached_teachers'].items():
        if sha(root/f)!=h:raise ValueError('cached teacher mismatch '+f)
    for r in rows:
        if sha(root/r['image'])!=r['image_sha256']:raise ValueError('image mismatch '+r['image_id'])
        if r['reference'] and sha(root/r['reference'])!=r['reference_sha256']:raise ValueError('reference mismatch '+r['image_id'])
    return rows

def mask_load(p,shape):
    a=np.asarray(Image.open(p).convert('L'))
    if a.shape!=shape or not set(np.unique(a))<={0,255}:raise ValueError('invalid mask '+str(p))
    return a>0

def generate(root,rows,cache,device='cpu'):
    from glasses_detector import GlassesSegmenter
    from tqdm.auto import tqdm
    cache.mkdir(parents=True,exist_ok=True)
    # New predictions stored in run-specific cache; do not mutate source dataset.
    for k in KINDS:
        need=[r for r in rows if not (root/'teachers'/r['image_id']/f'gd_{k}.png').is_file()]
        if not need:continue
        det=GlassesSegmenter(kind=k,size='medium',device=device)
        for r in tqdm(need,desc=k):
            i=r['image_id'];p=cache/i/f'gd_{k}.png';p.parent.mkdir(parents=True,exist_ok=True)
            im=Image.open(root/r['image']).convert('RGB');m=det.predict(im,format='mask',output_size=im.size)
            if m.size!=im.size:raise ValueError('teacher dimension mismatch '+i)
            tmp=p.with_suffix('.tmp');Image.fromarray((np.asarray(m.convert('L'))>127).astype('uint8')*255).save(tmp,format='PNG');tmp.replace(p)
        del det;gc.collect()

def setup(root,device):
    m,s=model62.load62(root/'v63_best.pt',device)
    if s['training_manifest_sha256']!=sha(root/'v63_training_manifest.csv'):raise ValueError('checkpoint provenance mismatch')
    return m,s,dict(np.load(root/'view_router.npz',allow_pickle=False))

def overlay(rgb,masks,geo):
    a=rgb.copy();colors={'frame_candidate':(255,165,0),'lens_image_left':(0,150,255),'lens_image_right':(0,150,255),'rim_image_left':(255,100,0),'rim_image_right':(255,100,0),'bridge_candidate':(190,0,220),'temple_visible_union':(0,220,90)}
    for k,color in colors.items():
        if k in masks:
            p=masks[k];a[p]=(.5*a[p]+.5*np.array(color)).astype('uint8')
    for k,g in geo.items():
        if 'centerline_xy' in g:cv2.polylines(a,[np.round(g['centerline_xy']).astype('int32')],False,(255,0,50),max(2,round(a.shape[1]/500)))
    return Image.fromarray(a)

def one(root,r,cache,out,m,s,weights,device,override=None, cached_only=False):
    i=r['image_id'];im=Image.open(root/r['image']).convert('RGB');rgb=np.asarray(im);ri=route(rgb,weights,override);od=out/i;od.mkdir(parents=True,exist_ok=True)
    rec=dict(image_id=i,image_sha256=r['image_sha256'],product_group=r['product_group'],category=r.get('category','unknown'),split=r.get('split','upload'),catalog_view=r.get('catalog_view'),route=ri,geometry={},flags=[],mask_files={},teacher_hashes={},status='candidate_only_not_production')
    ms=[]
    for k in KINDS:
        f=root/'teachers'/i/f'gd_{k}.png';f=f if f.is_file() else cache/i/f'gd_{k}.png'
        if not f.is_file():rec['flags']=['teacher_masks_missing'];rec['status']='blocked_missing_teacher';dump(od/'result.json',rec);return rec,[]
        ms.append(mask_load(f,rgb.shape[:2]));rec['teacher_hashes'][k]=sha(f)
    # Run all-view V6.3 for a retrospective comparison, not as the front-view measurement route.
    prob=model62.probability(m,s,im,device) if ri['view'] in ('side','oblique') or r.get('reference') else None
    masks,geo,flags=solve(rgb,ri,*ms,prob);rec['geometry']=geo;rec['flags']=flags
    for k,a in masks.items():
        p=od/f'{k}.png';Image.fromarray(a.astype('uint8')*255).save(p);rec['mask_files'][k]={'file':p.name,'sha256':sha(p),'pixels':int(a.sum())}
    pic=overlay(rgb,masks,geo);pic.thumbnail((900,450));pic.save(od/'overlay.jpg',quality=92); dump(od/'result.json',rec)
    mets=[]
    if r.get('reference'):
        g=mask_load(root/r['reference'],rgb.shape[:2]);pred={'glasses_detector_legs':ms[2], 'v63_refined':model62.refine(prob,rgb)}
        if 'temple_visible_union' in masks:pred['v7_routed_candidate']=masks['temple_visible_union']
        for n,p in pred.items():
            mm=metrics(p,g);mets.append(dict(image_id=i,category=r['category'],catalog_view=r['catalog_view'],routed_view=ri['view'],model=n,**mm));Image.fromarray(p.astype('uint8')*255).save(od/(n+'.png'))
    return rec,mets

def evaluate(root,out,device='cpu',cached_only=False):
    root,out=Path(root),Path(out);out.mkdir(parents=True,exist_ok=False);rows=verify(root);m,s,w=setup(root,device);cache=out/'fresh_teachers'
    if not cached_only:generate(root,rows,cache,'cpu')
    results=[];met=[]
    for r in rows:
        rec,mm=one(root,r,cache,out/'images',m,s,w,device,cached_only=cached_only);results.append(rec);met.extend(mm);print(r['image_id'],rec['route']['view'],rec['status'],list(rec['geometry']),flush=True)
    groups={k:fuse_product([r for r in results if r['product_group']==k]) for k in sorted({r['product_group'] for r in results})};dump(out/'results.json',results);dump(out/'product_geometry.json',groups)
    comp={};accepted={x['image_id'] for x in met if x['model']=='v7_routed_candidate'}
    for subset in ['all_available','matched_v7_candidates']:
        comp[subset]={}
        for model in sorted({x['model'] for x in met}):
            if subset=='all_available' and model=='v7_routed_candidate':continue
            xx=[x for x in met if x['model']==model and (subset=='all_available' or x['image_id'] in accepted)]
            if xx:comp[subset][model]={'images':len(xx),'mean_iou':float(np.mean([x['iou'] for x in xx])),'mean_boundary_f1':float(np.mean([x['boundary_f1'] for x in xx]))}
    summ={'status':'experimental_retrospective_not_fresh_accuracy','images':len(results),'teacher_complete_images':sum(r['status']!='blocked_missing_teacher' for r in results),'routed_unknown':sum(r['route']['view']=='unknown' for r in results),'front_geometry_images':sum('front_projected' in r['geometry'] for r in results),'temple_candidate_images':sum('temple_visible_union' in r['mask_files'] for r in results),'centerline_images':sum(any(k.startswith('temple_region_') for k in r['geometry']) for r in results),'centerline_candidates':sum(sum(k.startswith('temple_region_') for k in r['geometry']) for r in results),'retrospective_reference_images':sum(bool(r['reference']) for r in rows),'retrospective_v7_candidate_coverage':len(accepted),'retrospective_expected_side_oblique':sum(r['split']=='retrospective_40' and r['catalog_view'] in ('side','oblique') for r in rows),'benchmark':comp,'fresh_accuracy':None,'production_ready':False}
    dump(out/'summary.json',summ);dump(out/'retrospective_metrics.json',met);print(json.dumps(summ,indent=2));return summ

def user_product(package,images,output,overrides=None,device='cpu'):
    # Caller explicitly provides one product's files; grouping never inferred from arbitrary photos.
    package,output=Path(package),Path(output);verify(package);output.mkdir(parents=True,exist_ok=False);(output/'uploads').mkdir();m,s,w=setup(package,device);rows=[];images=list(map(Path,images));overrides=overrides or [None]*len(images)
    if not 1<=len(images)<=5 or len(overrides)!=len(images):raise ValueError('Supply 1–5 images and corresponding optional view overrides')
    for j,p in enumerate(images):
        i=f'upload_{j+1:02}';dst=output/'uploads'/f'{i}{p.suffix.lower()}';shutil.copy2(p,dst);rows.append(dict(image_id=i,image=str(dst.relative_to(output)),image_sha256=sha(dst),product_group='user_declared_product',category='unknown',split='upload'))
    generate(output,rows,output/'fresh_teachers','cpu');res=[]
    for r,v in zip(rows,overrides):res.append(one(output,r,output/'fresh_teachers',output/'images',m,s,w,device,v)[0])
    dump(output/'product_geometry.json',fuse_product(res));return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('out');p.add_argument('--device',default='cpu');p.add_argument('--cached-only',action='store_true');a=p.parse_args();torch.set_num_threads(4);cv2.setNumThreads(2);evaluate(a.root,a.out,a.device,a.cached_only)
