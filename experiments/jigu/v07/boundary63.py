"""V6.3 weak boundary labels and independent evaluation. Never infer GT from a teacher."""
import json,csv,math
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from temple_model import digest,read_csv,load_model,predict
from teacher62 import valid_inputs

def new_target(rgb,t,guards):
    # Only bright neutral, locally flat catalog pixels connected to image edge.
    # Internal enclosed gaps remain unknown; transparent arms may still be missed.
    h,w=t.shape; r=max(3,round(max(h,w)*.003)); p=t==1
    k=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*n+1,2*n+1))
    dil=lambda m,n:cv2.dilate(m.astype('uint8'),k(n))>0
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    bright=(rgb.min(2)>=245)&(rgb.max(2).astype(int)-rgb.min(2)<=7)&(cv2.morphologyEx(gray,cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))<=8)
    n,lab=cv2.connectedComponents(bright.astype('uint8'),connectivity=8)
    ids=np.unique(np.concatenate([lab[0],lab[-1],lab[:,0],lab[:,-1]]));ids=ids[ids!=0]
    bg=np.isin(lab,ids); protected=p.copy()
    for g in guards:protected|=g
    protected=dil(protected,r)
    near=dil(p,4*r) if p.any() else np.zeros_like(p)
    added=(t==255)&bg&near&~protected
    o=t.copy();o[added]=2
    return o,int(added.sum())

def build(root,old,out):
    root,old,out=map(Path,(root,old,out)); inputs={r['image_id']:r for r in valid_inputs(root)}; rows=read_csv(old/'training62.csv'); assert len(rows)==109 and len({r['image_id'] for r in rows})==109
    (out/'targets63').mkdir(parents=True,exist_ok=True); audit=[]; result=[]
    for r in rows:
        i=r['image_id'];assert all(r[k]==v for k,v in inputs[i].items()); assert digest(old/r['target62'])==r['target62_sha256']
        t=np.array(Image.open(old/r['target62'])); rgb=np.array(Image.open(root/r['image']).convert('RGB'));assert t.shape==rgb.shape[:2] and set(np.unique(t))<={0,1,2,255}
        guards=[]
        for name in ('gd_legs','gd_frames','gd_lenses','v5_temple'):
            f=root/'teachers'/i/(name+'.png')
            if f.is_file():
                a=np.array(Image.open(f).convert('L'));assert a.shape==t.shape and set(np.unique(a))<={0,255};guards.append(a>0)
        # A missing leg teacher is a reason to abstain, not assume empty foreground.
        if (root/'teachers'/i/'gd_legs.png').is_file(): u,added=new_target(rgb,t,guards)
        else:u,added=t.copy(),0
        assert np.array_equal(u[t!=255],t[t!=255]); f=out/'targets63'/(i+'.png');Image.fromarray(u).save(f)
        result.append({**r,'target62':str(f.relative_to(out)),'target62_sha256':digest(f),'new_positive':int((u==1).sum()),'new_component_negative':int((u==2).sum())})
        audit.append(dict(image_id=i,split=r['split'],category=r['category'],added_boundary_negatives=added,teacher_guard_count=len(guards)))
    for name,rs in [('training62.csv',result),('boundary_audit.csv',audit)]:
        with (out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    s={'images':len(rows),'added_pixels':sum(r['added_boundary_negatives'] for r in audit),'images_changed':sum(r['added_boundary_negatives']>0 for r in audit),'by_split':{s:sum(r['added_boundary_negatives'] for r in audit if r['split']==s) for s in ('train','proxy_val')},'independent_accuracy':None}
    (out/'boundary_summary.json').write_text(json.dumps(s,indent=2));return s

def metrics(p,g):
    p,g=np.asarray(p,bool),np.asarray(g,bool);assert p.shape==g.shape
    tp,fp,fn=map(lambda a:int(a.sum()),(p&g,p&~g,~p&g));u=tp+fp+fn
    edge=lambda a:a&~cv2.erode(a.astype('uint8'),np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
    pe,ge=edge(p),edge(g);tol=max(1,.002*math.hypot(*g.shape))
    if pe.any() and ge.any():
        a=float((cv2.distanceTransform((~ge).astype('uint8'),cv2.DIST_L2,5)[pe]<=tol).mean());b=float((cv2.distanceTransform((~pe).astype('uint8'),cv2.DIST_L2,5)[ge]<=tol).mean());bf=2*a*b/max(a+b,1e-12)
    else:bf=float(not pe.any() and not ge.any())
    return dict(tp=tp,fp=fp,fn=fn,iou=tp/u if u else 1.,dice=2*tp/(2*tp+fp+fn) if u else 1.,boundary_f1=bf,boundary_tolerance_px=tol)

def import_reviews(root,review_json,out):
    from PIL import ImageDraw
    root,out=Path(root),Path(out); rows=read_csv(root/'benchmark/review.csv'); j=json.loads(Path(review_json).read_text()); assert j['reviewer'].strip() and j['attestation'] is True
    entries=j['images']; assert set(entries)=={r['image_id'] for r in rows},'Complete all 40 references first'
    (out/'reference_masks').mkdir(parents=True,exist_ok=True); records=[]
    for r in rows:
        e=entries[r['image_id']]; assert e['image_sha256']==r['image_sha256'] and e['complete'] is True and e['state'] in ('visible','none'); assert digest(root/'benchmark'/r['image'])==r['image_sha256']
        im=Image.open(root/'benchmark'/r['image']); mask=Image.new('L',im.size); draw=ImageDraw.Draw(mask)
        for poly in e['polygons']:
            pts=poly['points'];assert len(pts)>=3 and all(len(p)==2 and 0<=p[0]<im.width and 0<=p[1]<im.height for p in pts);assert poly['mode'] in ('add','erase');draw.polygon([tuple(p) for p in pts],fill=255 if poly['mode']=='add' else 0)
        assert bool(np.asarray(mask).any())==(e['state']=='visible'); f=out/'reference_masks'/(r['image_id']+'.png');mask.save(f);records.append({**r,'reviewer':j['reviewer'],'evidence':'reviewer-declared original-only polygon tracing; not independently audited','mask_sha256':digest(f),'mask':str(f.relative_to(out)),'review_status':'verified_complete'})
    (out/'review_records.json').write_text(json.dumps(records,indent=2));return records

def benchmark(root,old,out,review_json,device='cuda',teachers=False):
    import model62
    root,old,out=map(Path,(root,old,out)); valid_inputs(root); records=import_reviews(root,review_json,out)
    a,sa=load_model(root/'baseline/v6_best.pt',device);b,sb=load_model(root/'baseline/v61_best.pt',device);c,sc=model62.load62(old/'best.pt',device);d,sd=model62.load62(out/'best.pt',device)
    assert sc['training_manifest_sha256']==digest(old/'training62.csv') and sd['training_manifest_sha256']==digest(out/'training62.csv')
    det=None
    if teachers:
        from glasses_detector import GlassesSegmenter
        det=GlassesSegmenter(kind='legs',size='medium',device='cpu')
    results=[]
    for r in records:
        im=Image.open(root/'benchmark'/r['image']).convert('RGB');g=np.array(Image.open(out/r['mask']))>0; pr=model62.probability(c,sc,im,device); p63=model62.probability(d,sd,im,device)
        ps={'v6':predict(a,sa,im,device),'v61':predict(b,sb,im,device),'v62_raw':pr>=.5,'v62_refined':model62.refine(pr,np.asarray(im)),'v63_raw':p63>=.5,'v63_refined':model62.refine(p63,np.asarray(im))}
        if det is not None:ps['glasses_detector']=np.array(det.predict(im,format='mask',output_size=im.size).convert('L'))>127
        for name,p in ps.items():results.append(dict(model=name,image_id=r['image_id'],category=r['category'],product_group=r['product_group'],view_index=r['view_index'],**metrics(p,g)))
    summary={}
    for name in sorted({r['model'] for r in results}):
        summary[name]={}
        for cat in ('overall','eyeglasses','sunglasses'):
            rs=[r for r in results if r['model']==name and (cat=='overall' or r['category']==cat)];t,f,n=[sum(r[k] for r in rs) for k in ('tp','fp','fn')];summary[name][cat]=dict(images=len(rs),micro_iou=t/(t+f+n) if t+f+n else None,precision=t/(t+f) if t+f else None,recall=t/(t+n) if t+n else None,mean_iou=float(np.mean([r['iou'] for r in rs])),mean_boundary_f1=float(np.mean([r['boundary_f1'] for r in rs])))
    result={'status':'reviewer_declared_reference_benchmark_not_certification','summary':summary,'per_image':results};(out/'benchmark.json').write_text(json.dumps(result,indent=2));return result
