"""Weak teacher fusion. Unknown and conflicting regions never become negatives by complement."""
from pathlib import Path
import json,csv,gc
import cv2,numpy as np
from PIL import Image
from temple_model import digest,read_csv
from correction_model import check_data

def write_csv(p,rows):
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def morphology(m,r,op):
    return op(m.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0
def dil(m,r):return morphology(m,r,cv2.dilate)
def ero(m,r):return morphology(m,r,cv2.erode)
def load_mask(p,shape):
    if not p.is_file():return None
    a=np.asarray(Image.open(p).convert('L'));assert a.shape==shape and set(np.unique(a))<={0,255},str(p);return a>0
def valid_inputs(root):
    root=Path(root);orig=check_data(root);rows=read_csv(root/'inputs.csv');meta=json.loads((root/'v62_inputs_summary.json').read_text());assert digest(root/'inputs.csv')==meta['inputs_sha256'] and digest(root/'baseline/v61_best.pt')==meta['baseline_v61_sha256'];assert len(rows)==109
    old={r['image_id']:r for r in orig};train={r['product_group'] for r in orig if r['split']=='train'};bench=read_csv(root/'benchmark/review.csv');assert len({r['image_sha256'] for r in rows+bench})==149
    for r in rows:
        assert digest(root/r['image'])==r['image_sha256']
        if r['image_id'] in old:assert r==old[r['image_id']]
        else:assert r['split']=='train' and r['view_index']=='0' and not r['target'] and r['product_group'] in train
    for r in read_csv(root/'cached_teacher_hashes.csv'):assert digest(root/r['file'])==r['sha256']
    return rows

def generate_missing(root,rows,device='cpu'):
    from glasses_detector import GlassesSegmenter
    from tqdm.auto import tqdm
    root=Path(root);report=[]
    for k in ['frames','legs','lenses']:
        missing=[r for r in rows if not (root/'teachers'/r['image_id']/f'gd_{k}.png').is_file()]
        if not missing:continue
        detector=GlassesSegmenter(kind=k,size='medium',device=device)
        for r in tqdm(missing,desc=k):
            p=root/'teachers'/r['image_id']/f'gd_{k}.png';p.parent.mkdir(parents=True,exist_ok=True)
            try:
                im=Image.open(root/r['image']).convert('RGB');m=detector.predict(im,format='mask',output_size=im.size);assert m.size==im.size
                a=(np.asarray(m.convert('L'))>127).astype('uint8')*255;tmp=p.with_suffix('.tmp');Image.fromarray(a).save(tmp,format='PNG');tmp.replace(p)
                report.append({'image_id':r['image_id'],'kind':k,'status':'generated','sha256':digest(p),'error':''})
            except Exception as e:report.append({'image_id':r['image_id'],'kind':k,'status':'failed','sha256':'','error':str(e)})
        del detector;gc.collect()
        if report:write_csv(root/'fresh_teacher_report.csv',report)
    assert all((root/'teachers'/r['image_id']/f'gd_{k}.png').is_file() for r in rows for k in ['frames','legs','lenses']), 'Teacher generation incomplete; inspect fresh_teacher_report.csv and rerun'

def paired_lenses(mask):
    # Catalog front hypothesis: two separated, plausible components. No front assumption on arbitrary uploads.
    h,w=mask.shape;n,lab,stats,cent=cv2.connectedComponentsWithStats(mask.astype('uint8'),8);ids=[i for i in range(1,n) if .008*h*w<=stats[i,4]<=.38*h*w and .4<=stats[i,2]/max(1,stats[i,3])<=3.5]
    ids=sorted(ids,key=lambda i:stats[i,4],reverse=True)[:2]
    if len(ids)!=2:return np.zeros_like(mask)
    i,j=sorted(ids,key=lambda i:cent[i,0]);a,b=stats[i],stats[j];ratio=a[4]/b[4];gap=b[0]-(a[0]+a[2]);
    if not(.48<=ratio<=2.1 and -.03*w<=gap<=.35*w and abs(cent[i,1]-cent[j,1])<.15*h and cent[j,0]-cent[i,0]>.12*w):return np.zeros_like(mask)
    return (lab==i)|(lab==j)

def fuse(rgb,old,gd_frame,gd_legs,gd_lens,v5_frame,v5_lens,v5_rim,v5_bridge,category,view):
    shape=rgb.shape[:2];r=max(2,round(max(shape)*.004));margin=max(6,round(max(shape)*.012));empty=np.zeros(shape,bool)
    old_pos=old==1;old_bg=old==0;old_neg=old==2
    t=np.full(shape,255,np.uint8)
    if any(m is None for m in [gd_frame,gd_legs,gd_lens]):return t,{'status':'missing_teacher'}
    # Corroboration, not statistical independence: V5 itself used Glasses Detector evidence.
    leg_guard=dil(gd_legs,margin)|dil(old_pos,margin)
    frame_evidence=empty.copy()
    for m in [v5_frame,v5_rim,v5_bridge]:
        if m is not None:frame_evidence|=m
    frame_core=ero(gd_frame & frame_evidence,r)
    lens_pair=paired_lenses(gd_lens) if view=='0' else empty
    # Lens support from existing V5, or a paired frontal hypothesis, or conservative dark interior on sunglasses.
    lens_core=empty.copy()
    if v5_lens is not None:lens_core|=ero(gd_lens & v5_lens,r)
    if lens_pair.any():lens_core|=ero(lens_pair,r)
    if category=='sunglasses' and view in ('0','1'):
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);dark=gray<110
        # Low-texture dark region inside the lens mask; weak evidence only, not a true lens label.
        smooth=cv2.GaussianBlur(gray,(0,0),2);texture=np.abs(gray.astype('float32')-smooth.astype('float32'))<10
        lens_core|=ero(gd_lens & dark & texture,r)
    conflict=dil(lens_core|frame_core,r)&old_pos
    positive=old_pos & dil(gd_legs,r) & ~conflict
    # Keep boundaries uncertain, and never infer hidden arms or full negative front photographs.
    negative=(frame_core|lens_core)&~leg_guard & ~old_bg
    if not old_pos.any() and not lens_pair.any():negative[:]=False
    if old_pos.any() and not gd_legs.any():negative[:]=False
    # background from previous known background only; new frontal samples have no background assumption.
    t[old_bg]=0;t[negative]=2;t[positive]=1
    info={'status':'ready' if positive.any() or negative.any() else 'no_usable_component_evidence','positive':int(positive.sum()),'old_positive':int(old_pos.sum()),'background':int(old_bg.sum()),'component_negative':int(negative.sum()),'lens_negative':int((negative&lens_core).sum()),'frame_negative':int((negative&frame_core).sum()),'prior_negative_kept':int((negative&old_neg).sum()),'conflicting_positive_ignored':int(conflict.sum()),'unknown':int((t==255).sum()),'paired_frontal_lenses':bool(lens_pair.any())}
    return t,info

def build_targets(root,out,require_all=True):
    root,out=Path(root),Path(out);rows=valid_inputs(root);out.mkdir(parents=True,exist_ok=True);(out/'targets62').mkdir(exist_ok=True);(out/'previews').mkdir(exist_ok=True);audit=[];ready=[]
    for row in rows:
        im=Image.open(root/row['image']).convert('RGB');rgb=np.asarray(im);shape=rgb.shape[:2];old=np.asarray(Image.open(root/row['target'])) if row['target'] else np.full(shape,255,np.uint8);folder=root/'teachers'/row['image_id'];names=['gd_frames','gd_legs','gd_lenses','v5_frame','v5_lens','v5_rim','v5_bridge'];ms=[load_mask(folder/(k+'.png'),shape) for k in names]
        t,info=fuse(rgb,old,*ms,row['category'],row['view_index']);info={'image_id':row['image_id'],'category':row['category'],'split':row['split'],'product_group':row['product_group'],'view_index':row['view_index'],**info};audit.append(info)
        if info['status']!='ready':continue
        p=out/'targets62'/f"{row['image_id']}.png";Image.fromarray(t).save(p);ready.append({**row,'target62':str(p.relative_to(out)),'target62_sha256':digest(p),'new_positive':info['positive'],'new_component_negative':info['component_negative']})
        a=rgb.copy()
        for v,c in [(1,[30,220,100]),(2,[235,40,45])]:m=t==v;a[m]=(.45*rgb[m]+.55*np.array(c)).astype('uint8')
        pic=Image.fromarray(a);pic.thumbnail((600,300));pic.save(out/'previews'/f"{row['image_id']}.jpg",quality=90)
    fields=sorted({k for x in audit for k in x});write_csv(out/'teacher_audit.csv',[{k:r.get(k,'') for k in fields} for r in audit]);assert ready;write_csv(out/'training62.csv',ready)
    summ={'input_images':len(rows),'ready_candidates':len(ready),'missing_teacher_images':sum(x['status']=='missing_teacher' for x in audit),'no_usable_component_evidence':sum(x['status']=='no_usable_component_evidence' for x in audit),'by_split':{s:sum(r['split']==s for r in ready) for s in ['train','proxy_val']},'by_category':{c:{'ready':sum(r['category']==c for r in ready),'positive_pixels':sum(x.get('positive',0) for x in audit if x['category']==c),'component_negative_pixels':sum(x.get('component_negative',0) for x in audit if x['category']==c),'lens_negative_pixels':sum(x.get('lens_negative',0) for x in audit if x['category']==c)} for c in ['eyeglasses','sunglasses']},'independent_accuracy':None}
    (out/'teacher_summary.json').write_text(json.dumps(summ,indent=2));print(json.dumps(summ,indent=2));assert not require_all or summ['missing_teacher_images']==0
    return ready
