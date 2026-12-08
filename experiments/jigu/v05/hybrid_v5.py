"""V5: screened pseudo-labels, not training ground truth."""
from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib,shutil,re
import cv2,numpy as np,pandas as pd
from PIL import Image
import hybrid_v2 as v2
import hybrid_v3 as v3
VERSION='5.0.0'
NEUTRAL=['frame','rim','bridge','temple','lens','nose_pad','hinge']
ANATOMICAL=['frame','left_rim','right_rim','bridge','left_temple','right_temple','left_lens','right_lens','nose_pad','left_hinge','right_hinge']
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def decode(r):
    h,w=r['size'];c=np.array(r['counts'],dtype=np.int64)
    if len(c)==0 or (c<0).any() or c.sum()!=h*w:raise ValueError('invalid RLE')
    return np.repeat(np.arange(len(c),dtype=np.uint8)%2,c).reshape((h,w),order='F').astype(bool)
def cc(m):return cv2.connectedComponentsWithStats(m.astype('uint8'),connectivity=8)
def topology(m):
    n,_,_,_=cc(m);k,l,_,_=cc(~m);exterior=set(np.unique(np.r_[l[0],l[-1],l[:,0],l[:,-1]]));return n-1,sum(i not in exterior for i in range(1,k))
def repair_rim(m,ap):
    n,h=topology(m);info={'components_before':n,'holes_before':h}
    if ap is None:return None,dict(info,status='no_closed_aperture_support')
    x,y,X,Y=v2.bbox(m|ap);x=max(0,x-2);y=max(0,y-2);X=min(m.shape[1],X+2);Y=min(m.shape[0],Y+2)
    r=m[y:Y,x:X];a=ap[y:Y,x:X];count,lab,stats,_=cc(r);opts=[]
    for i in range(1,count):
        ret=float(stats[i,4])/v2.area(r)
        if ret<.85:continue
        comp=lab==i; ag=max((v2.iou(z,a) for z in v2.holes(comp)),default=0.);sup=v2.inside(v3.boundary(a),v2.dilate(comp,max(2,round((v2.bbox(a)[2]-v2.bbox(a)[0])*.015))))
        if topology(comp)==(1,1) and ag>=.85 and sup>=.95:opts.append((ag,ret,sup,comp))
    if not opts:return None,dict(info,status='quarantine_no_single_supported_ring')
    ag,ret,sup,comp=max(opts,key=lambda t:(t[0],t[1]));result=np.zeros_like(m);result[y:Y,x:X]=comp
    return result,dict(info,status='retained_clean_ring' if n==1 else 'removed_disconnected_fragments',components_after=1,holes_after=1,retained_fraction=ret,removed_pixels=v2.area(m)-v2.area(result),aperture_iou=ag,boundary_support=sup)
def catalog_view(row,a):
    src=str(row.get('source_path',''));idx=str(row.get('view_index',''));g=a['view_candidate']['candidate'];pat=re.fullmatch(r'train/(eyeglasses|sunglasses)/[^/]+/product/[a-zA-Z0-9-]+_([0-3])\.jpg',src)
    if not pat or pat[2]!=idx or pat[1]!='eyeglasses':return {'candidate':'unknown','confirmed':False,'reason':'unsupported_or_unvalidated_catalog_metadata','geometry_candidate':g}
    prior={'0':'front','1':'oblique','2':'side_like','3':'folded'}[idx];agrees=g in (('front_or_rear_like','oblique_or_front_like') if idx in ('0','3') else ('side_top_or_oblique_like','oblique_or_front_like'))
    return {'candidate':prior if agrees else 'unknown','catalog_prior':prior,'geometry_agrees':agrees,'confirmed':False,'mirrored':None,'reason':'weak_catalog_prior' if agrees else 'catalog_geometry_conflict'}
def neutral(n):
    if n=='frame_candidate':return 'frame'
    if n=='bridge_candidate':return 'bridge'
    for pre,k in [('lens_image_','lens'),('rim_image_','rim'),('temple_candidate_','temple'),('nose_pad_local_','nose_pad'),('hinge_local_','hinge')]:
        if n.startswith(pre):return k
    return None
def weak_side(n,view):
    if view['candidate']=='front' and n.startswith(('lens_image_','rim_image_')):return ('right' if n.endswith('left') else 'left')+'_'+neutral(n)
    return None
def screen(n,m,masks,aps,a,view):
    cls=neutral(n);whole=masks['eyewear'];width=v2.bbox(whole)[2]-v2.bbox(whole)[0]
    if cls is None:return None,{'status':'reference_silhouette_only'}
    if cls=='rim':return repair_rim(m,aps.get(n[4:]))
    if cls=='lens':
        ap=aps.get(n[5:]);t=v2.union([v for k,v in masks.items() if k.startswith('temple_candidate_')],m.shape);overlap=v2.area(m&t)/v2.area(m);ag=v2.iou(m,ap) if ap is not None else None
        info={'aperture_iou':ag,'temple_overlap_fraction':overlap,'visibility_verified':False}
        if view.get('catalog_prior')=='folded' or overlap>.01 or ag is None or ag<.90:return None,dict(info,status='quarantine_lens_visibility_or_aperture')
        return m,dict(info,status='screened_lens_candidate')
    if cls in ('hinge','nose_pad'):
        info={'status':'quarantine_small_part_requires_independent_confirmation'};anchors=[p['hinge_xy_px'] for p in a['landmarks'].values() if 'hinge_xy_px' in p]
        if cls=='hinge' and anchors:
            yy,xx=np.where(m);info['nearest_hinge_distance_px']=min(float(np.min(np.hypot(xx-x,yy-y))) for x,y in anchors)
        return None,info
    if cls=='temple' and a['pixel_measurements'].get(n,{}).get('centerline',{}).get('status')!='projected_centerline_candidate':return None,{'status':'quarantine_no_supported_centerline'}
    if v2.border(m) or v2.inside(m,v2.dilate(whole,max(1,round(width*.005))))<.95:return None,{'status':'quarantine_containment'}
    return m,{'status':'screened_observed_candidate'}
def run(src,out,original_root=None):
    src=Path(src);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    for f in ['masks','previews','geometry']: (out/f).mkdir()
    sel=pd.read_csv(src/'selection.csv',dtype=str,keep_default_na=False);q=pd.read_csv(src/'quality_report.csv',keep_default_na=False)
    if sel.image.duplicated().any() or not sel.split.eq('train').all() or q.image.duplicated().any() or set(q.image)!=set(sel.image):raise ValueError('selection mismatch')
    rows={r['image']:r for r in sel.to_dict('records')};coco={'info':{'description':'Screened pseudo-labels, not training ground truth'},'images':[],'annotations':[],'categories':[{'id':i+1,'name':c} for i,c in enumerate(NEUTRAL)]};audit=[];images=[];groups=defaultdict(list);objects=[];geometry=[];verified=0
    for i,r in enumerate(q.to_dict('records'),1):
        row=rows[r['image']];key=Path(row['image']).stem
        assert key==r['folder'] and row['image'].startswith('images/train/') and '..' not in Path(row['image']).parts
        if r['status']!='draft_not_training_ready':images.append({'image':row['image'],'status':'prior_rejected','reason':r.get('error','')});continue
        p=src/key;a=read(p/'annotations.json');masks={};assert a['image']==row['image'] and a['candidate_group']==row['candidate_group']
        for o in a['objects']:
            assert Path(o['mask_file']).name==o['mask_file'];m=v2.read_mask(p/o['mask_file']);assert np.array_equal(m,decode(o['rle'])) and v2.area(m)==o['area_px'] and v2.bbox(m)==o['bbox_xyxy_exclusive'];masks[o['component']]=m;verified+=1
        shape=masks['eyewear'].shape;view=catalog_view(row,a);aps={}
        for side,ap in a['apertures'].items():
            if 'mask_file' not in ap:continue
            assert Path(ap['mask_file']).name==ap['mask_file'];m=v2.read_mask(p/ap['mask_file']);assert m.shape==shape
            fn=f'geometry/{key}_{side}.png';shutil.copy2(p/ap['mask_file'],out/fn);geometry.append({'image':row['image'],'side':side,'mask_file':fn,'status':ap['status'],'not_visible_training_mask':True,'bbox':v2.bbox(m)})
            if ap['status']=='closed_frame_aperture_candidate':aps[side]=m
        with Image.open(p/'original_preview.jpg') as im:preview=im.convert('RGB');preview.save(out/'previews'/f'{key}_original.jpg',quality=94)
        overlay=np.array(preview);retained=0;polygons=0
        for n,m in masks.items():
            result,info=screen(n,m,masks,aps,a,view);cls=neutral(n);rid=f'{key}__{n}';record={'candidate_id':rid,'image':row['image'],'group':row['candidate_group'],'component':n,'neutral_class':cls,'weak_anatomical_hypothesis':weak_side(n,view),'confirmed_anatomical_class':None,**info};audit.append(record)
            if result is None:continue
            assert not (result&~m).any();fn=f'masks/{rid}.png';Image.fromarray(result.astype('uint8')*255).save(out/fn);b=v2.bbox(result);rle=v2.rle(result);assert np.array_equal(result,decode(rle));poly=v2.polygon_candidate(result);polygons+=poly['status']=='draft_polygon_only';retained+=1
            objects.append({'candidate_id':rid,'image':row['image'],'product_group':row['product_id'],'candidate_group':row['candidate_group'],'neutral_class':cls,'weak_anatomical_hypothesis':record['weak_anatomical_hypothesis'],'confirmed_anatomical_class':None,'mask_file':fn,'mask_sha256':sha(out/fn),'status':'screened_pseudo_label_not_ground_truth','polygon':poly,'screening':info})
            coco['annotations'].append({'id':len(coco['annotations'])+1,'image_id':i,'category_id':NEUTRAL.index(cls)+1,'bbox':[b[0],b[1],b[2]-b[0],b[3]-b[1]],'area':v2.area(result),'segmentation':rle,'iscrowd':0,'candidate_id':rid})
            color={'rim':(32,205,250),'lens':(65,220,110),'temple':(235,145,20),'frame':(120,110,210),'bridge':(255,80,100)}[cls];small=cv2.resize(result.astype('uint8'),(overlay.shape[1],overlay.shape[0]),interpolation=cv2.INTER_NEAREST)>0;overlay[small]=(.55*overlay[small]+.45*np.array(color)).astype('uint8')
        Image.fromarray(overlay).save(out/'previews'/f'{key}_screened.jpg',quality=92)
        if original_root:
            original=Path(original_root)/row['image'];assert sha(original)==row['sha256'];assert Image.open(original).size==(shape[1],shape[0])
        coco['images'].append({'id':i,'file_name':row['image'],'width':shape[1],'height':shape[0],'sha256':row['sha256'],'product_group':row['product_id'],'annotation_completeness':'unknown'})
        groups[row['candidate_group']].append({'image':row['image'],'view':view,'pixel_measurements':a['pixel_measurements'],'landmarks':a['landmarks'],'physical_mm':None});images.append({'image':row['image'],'status':'screened_not_training_ready','view':view['candidate'],'view_prior':view.get('catalog_prior'),'retained':retained,'polygon_candidates':polygons})
        if i%10==0:print(f'{i}/{len(q)} processed',flush=True)
    dump(out/'screened_neutral_coco_rle.json',coco);dump(out/'candidate_index.json',objects);dump(out/'geometry_apertures.json',geometry);dump(out/'group_observations.json',dict(groups));pd.DataFrame(audit).to_csv(out/'component_audit.csv',index=False);pd.DataFrame(images).to_csv(out/'image_audit.csv',index=False)
    pd.DataFrame([{'candidate_id':o['candidate_id'],'mask_sha256':o['mask_sha256'],'image':o['image'],'neutral_class':o['neutral_class'],'suggested_anatomical_class':o['weak_anatomical_hypothesis'] or '','approved_class':'','decision':'','reviewer':'','evidence':''} for o in objects]).to_csv(out/'candidate_review.csv',index=False)
    pd.DataFrame([{'image':r['file_name'],'sha256':r['sha256'],'all_visible_11_classes_reviewed':'','reviewer':'','evidence':''} for r in coco['images']]).to_csv(out/'image_completeness_review.csv',index=False)
    rim=[r for r in audit if r['neutral_class']=='rim'];summary={'version':VERSION,'images_attempted':len(q),'images_screened':len(coco['images']),'prior_rejected':len(q)-len(coco['images']),'input_rle_exact':verified,'candidate_groups':len(groups),'view_candidates':dict(Counter(r.get('view','rejected') for r in images)),'rims_attempted':len(rim),'rim_status':dict(Counter(r['status'] for r in rim)),'retained_neutral_masks':len(objects),'retained_by_class':dict(Counter(o['neutral_class'] for o in objects)),'retained_polygon_candidates':sum(o['polygon']['status']=='draft_polygon_only' for o in objects),'weak_anatomical_hypotheses':sum(o['weak_anatomical_hypothesis'] is not None for o in objects),'verified_anatomical_labels':0,'verified_training_images':0,'physical_calibration_groups':0,'geometry_apertures':len(geometry),'original_hashes_reverified':bool(original_root)};dump(out/'summary.json',summary);return summary

def class_compatible(neutral_class,cls):
    return cls in ANATOMICAL and (cls==neutral_class or cls in ('left_'+neutral_class,'right_'+neutral_class))

def export_reviewed(screened,original_root,dest):
    """Export only fully reviewed images. No decisions synthesized; no validation split generated."""
    src=Path(screened);root=Path(original_root);dest=Path(dest)
    candidates=read(src/'candidate_index.json');coco=read(src/'screened_neutral_coco_rle.json')
    dec=pd.read_csv(src/'candidate_review.csv',dtype=str,keep_default_na=False);img=pd.read_csv(src/'image_completeness_review.csv',dtype=str,keep_default_na=False)
    if dec.candidate_id.duplicated().any() or img.image.duplicated().any():raise ValueError('duplicate review records')
    d={r['candidate_id']:r for r in dec.to_dict('records')};i={r['image']:r for r in img.to_dict('records')};by=defaultdict(list)
    for c in candidates:by[c['image']].append(c)
    verified=[];skipped=[];ann=[]
    for image in coco['images']:
        f=image['file_name'];r=i.get(f,{})
        if not (r.get('all_visible_11_classes_reviewed','').lower()=='true' and r.get('reviewer','').strip() and r.get('evidence','').strip() and r.get('sha256')==image['sha256']):skipped.append(f);continue
        path=root/f
        if sha(path)!=image['sha256'] or Image.open(path).size!=(image['width'],image['height']):raise ValueError('original identity mismatch')
        approved=[];complete=True
        for c in by[f]:
            row=d.get(c['candidate_id'],{});decision=row.get('decision','').lower();cls=row.get('approved_class','')
            if not (decision in ('approve','reject') and row.get('reviewer','').strip() and row.get('evidence','').strip() and row.get('mask_sha256')==c['mask_sha256'] and row.get('image')==f):complete=False;break
            if decision=='reject':continue
            if not class_compatible(c['neutral_class'],cls):raise ValueError('incompatible reviewed class')
            mpath=src/c['mask_file'];assert sha(mpath)==c['mask_sha256'];m=v2.read_mask(mpath);assert m.shape==(image['height'],image['width']);b=v2.bbox(m)
            approved.append({'image_id':image['id'],'category_id':ANATOMICAL.index(cls)+1,'segmentation':v2.rle(m),'bbox':[b[0],b[1],b[2]-b[0],b[3]-b[1]],'area':v2.area(m),'iscrowd':0,'reviewer':row['reviewer'],'evidence':row['evidence']})
        if not complete or not approved:skipped.append(f);continue
        verified.append(image);ann.extend(approved)
    if not verified:return {'status':'blocked_no_fully_reviewed_images','exported_images':0,'exported_annotations':0,'skipped':len(skipped)}
    dest.mkdir(parents=True,exist_ok=False)
    for im in verified:
        target=dest/im['file_name'];target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/im['file_name'],target)
    for k,a in enumerate(ann,1):a['id']=k
    dump(dest/'reviewed_train_coco_rle.json',{'info':{'description':'Reviewer-approved training subset; not independently benchmarked'},'images':verified,'annotations':ann,'categories':[{'id':i+1,'name':c} for i,c in enumerate(ANATOMICAL)]})
    return {'status':'reviewed_subset_exported_not_production_certified','exported_images':len(verified),'exported_annotations':len(ann),'skipped':len(skipped)}

def benchmark(pred_path,gt_path,train_product_groups=()):
    """Independent held-out COCO RLE evaluation. GT must have explicit exhaustive review.
    One-to-one assignment at IoU>=0.5; unmatched GT counts as FN; unmatched predictions FP.
    This is not COCO AP. No landmark benchmark without independent coordinate labels.
    """
    from scipy.optimize import linear_sum_assignment
    pred=read(pred_path);gt=read(gt_path);names=lambda obj:{c['id']:c['name'] for c in obj['categories']}
    pc,gc=names(pred),names(gt)
    if set(pc.values())!=set(gc.values()):raise ValueError('prediction and GT taxonomies differ')
    def index(obj):
        if len({i['file_name'] for i in obj['images']})!=len(obj['images']):raise ValueError('duplicate image names')
        return {i['file_name']:i for i in obj['images']}
    pi,gi=index(pred),index(gt);scores={c:{'tp':0,'fp':0,'fn':0,'ious':[],'dice':[]} for c in gc.values()}
    if not gi or set(pi)!=set(gi):raise ValueError('require predictions for every held-out image, even empty')
    for file,g in gi.items():
        p=pi[file]
        if not (g.get('exhaustive_independent_review') is True and str(g.get('reviewer','')).strip() and str(g.get('product_group','')).strip() and g.get('split') in ('val','test')):raise ValueError('GT not independently reviewed held-out data')
        if g['product_group'] in set(train_product_groups):raise ValueError('product leakage')
        if not g.get('sha256') or g['sha256']!=p.get('sha256') or (g['height'],g['width'])!=(p['height'],p['width']):raise ValueError('image mismatch')
        shape=(g['height'],g['width'])
        for name in scores:
            G=[decode(a['segmentation']) for a in gt['annotations'] if a['image_id']==g['id'] and gc[a['category_id']]==name];P=[decode(a['segmentation']) for a in pred['annotations'] if a['image_id']==p['id'] and pc[a['category_id']]==name]
            if any(x.shape!=shape or not x.any() for x in G+P):raise ValueError('invalid evaluation mask')
            m=np.array([[v2.iou(x,y) for y in P] for x in G]);pairs=[]
            if G and P:
                # Cardinality first, IoU second among matches above threshold.
                weight=(m>=.5)*(max(len(G),len(P))+m);u,v=linear_sum_assignment(-weight);pairs=[float(m[x,y]) for x,y in zip(u,v) if m[x,y]>=.5]
            s=scores[name];s['tp']+=len(pairs);s['fp']+=len(P)-len(pairs);s['fn']+=len(G)-len(pairs);s['ious']+=pairs;s['dice'] += [2*x/(1+x) for x in pairs]
    result={}
    for c,s in scores.items():
        t,f,n=s['tp'],s['fp'],s['fn'];result[c]={'tp':t,'fp':f,'fn':n,'precision':t/(t+f) if t+f else None,'recall':t/(t+n) if t+n else None,'matched_mean_iou':float(np.mean(s['ious'])) if s['ious'] else None,'matched_mean_dice':float(np.mean(s['dice'])) if s['dice'] else None}
    return {'images':len(gi),'per_class':result,'note':'IoU 0.5 instance matching, not mAP. Matched IoU excludes misses; examine recall and precision.'}
