"""V4 multi-view candidate annotation. Never certifies pseudo-labels as truth."""
from pathlib import Path
import hashlib, json, math, re, tempfile
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import hybrid_v1 as v1
import hybrid_v2 as v2
import hybrid_v3 as v3
VERSION='4.0.0'
CLASSES=['frame','left_rim','right_rim','bridge','left_temple','right_temple','left_lens','right_lens','nose_pad','left_hinge','right_hinge']
PROMPTS={'eyewear':'pair of glasses','frame':'eyeglass frame','temple':'eyeglass temple arm','bridge':'eyeglass nose bridge','lens':'lens of glasses'}

def dump(path,obj): Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False))
def product_key(row):
    # Catalog group may contain several different SKUs. Suffix convention is a hypothesis, not a confirmed view or color.
    src=str(row.get('source_path','')).replace('\\','/'); parts=src.split('/')
    if len(parts)<5 or parts[3]!='product':return None
    if not str(row.get('product_id','')).strip():return None
    stem=Path(parts[-1]).stem.lower()
    m=re.fullmatch(r'([a-z0-9][a-z0-9-]+)_([wm]?\d+)',stem)
    if not m:return None
    return f"{row['product_id']}|{m.group(1)}"

def select_pilot(manifest,products=20,seed=42):
    if products<1:raise ValueError('products must be positive')
    required={'image','source_path','product_id','category','split','sha256'}
    if not required<=set(manifest):raise ValueError('Missing manifest fields: '+str(required-set(manifest)))
    if manifest.image.duplicated().any():raise ValueError('Duplicate manifest image paths')
    splits=manifest.groupby('product_id').split.nunique(); bad=set(splits[splits>1].index)
    dup=set(manifest.loc[manifest.sha256.duplicated(False),'sha256'])
    rows=[]; excluded=Counter()
    for r in manifest.to_dict('records'):
        if r['split']!='train':continue
        if not str(r['image']).startswith('images/train/') or '..' in Path(r['image']).parts:excluded['invalid_train_path']+=1;continue
        if r['product_id'] in bad:excluded['product_split_conflict']+=1;continue
        if not str(r['sha256']) or r['sha256'] in dup:excluded['duplicate_or_missing_hash']+=1;continue
        key=product_key(r)
        if not key:excluded['not_catalog_product_or_unknown_sku_pattern']+=1;continue
        rows.append({**r,'candidate_group':key,'identity_status':'filename_group_hypothesis'})
    df=pd.DataFrame(rows)
    if df.empty:return df,{'selected_groups':0,'selected_images':0,'groups_with_4_or_more':0,'excluded':dict(excluded)}
    rng=np.random.default_rng(seed); groups=[]
    for key,g in df.groupby('candidate_group'):
        if len(g)<2:continue
        # More catalog views preferred, preserve category balance when possible.
        groups.append((key,g.sort_values('source_path').head(5),float(rng.random())))
    groups.sort(key=lambda t:(-min(len(t[1]),4),t[2])); picked=[]; used=set()
    for cat in ('eyeglasses','sunglasses'):
        for k,g,_ in groups:
            if sum(x[1].iloc[0]['category']==cat for x in picked)>=products//2:break
            if k not in used and g.iloc[0]['category']==cat:picked.append((k,g));used.add(k)
    for k,g,_ in groups:
        if len(picked)>=products:break
        if k not in used:picked.append((k,g));used.add(k)
    result=pd.concat([g for _,g in picked],ignore_index=True) if picked else df.iloc[:0].copy()
    return result,{'selected_groups':len(picked),'selected_images':len(result),'groups_with_4_or_more':sum(len(g)>=4 for _,g in picked),'excluded':dict(excluded),'candidate_identity_only':True,'distinct_angles_not_verified':True}

def view_candidate(masks):
    whole=masks['eyewear']; b=v2.bbox(whole); w=b[2]-b[0]; h=b[3]-b[1]
    L=masks.get('lens_image_left');R=masks.get('lens_image_right');temples=[m for n,m in masks.items() if n.startswith('temple_candidate_')]
    metrics={'silhouette_aspect':w/h,'temple_count':len(temples)}
    if L is not None and R is not None:
        a,c=v2.bbox(L),v2.bbox(R);lw=a[2]-a[0];rw=c[2]-c[0];lh=a[3]-a[1];rh=c[3]-c[1]
        metrics.update(lens_width_ratio=min(lw,rw)/max(lw,rw),lens_height_ratio=min(lh,rh)/max(lh,rh),vertical_offset_ratio=abs(a[1]+a[3]-c[1]-c[3])/(2*max(lh,rh)))
        if metrics['lens_width_ratio']>=.78 and metrics['lens_height_ratio']>=.78 and metrics['vertical_offset_ratio']<=.15:
            return {'candidate':'front_or_rear_like','alternatives':['front','rear','mild_oblique'],'evidence':metrics,'confirmed':False}
        return {'candidate':'oblique_or_front_like','alternatives':['oblique','front','rear'],'evidence':metrics,'confirmed':False}
    if temples:return {'candidate':'side_top_or_oblique_like','alternatives':['left_side','right_side','top','oblique'],'evidence':metrics,'confirmed':False}
    return {'candidate':'unknown','alternatives':[],'evidence':metrics,'confirmed':False}

def small_gate(mask,whole,anchor,kind):
    if mask.shape!=whole.shape or not mask.any():return False,'invalid_mask'
    b=v2.bbox(whole); width=b[2]-b[0]; h=b[3]-b[1];a=v2.area(mask);bb=v2.bbox(mask)
    if a<5 or a/v2.area(whole)>.035 or max(bb[2]-bb[0],bb[3]-bb[1])>.16*max(width,h):return False,'size_not_local'
    if v2.inside(mask,v2.dilate(whole,max(1,round(width*.008))))<.95:return False,'outside_eyewear'
    x,y=map(int,anchor);yy,xx=np.where(mask);d=float(np.min(np.hypot(xx-x,yy-y)))
    if d>.035*max(width,h):return False,'far_from_anchor'
    if v2.border(mask) or len(v2.components(mask))!=1:return False,'border_or_fragmented'
    return True,'local_geometry_screen_only'

def infer_masks(predictor,path,prompt,shape):
    result=predictor(text=[prompt])[0]; out=[]
    if result.masks is None:return out
    for a in result.masks.data.cpu().numpy():
        # Do not stretch letterboxed masks; retina_masks must return native shape.
        if a.shape!=shape:raise ValueError(f'SAM output {a.shape} differs from image {shape}')
        m=a>.5
        if m.any():out.append(m)
    return out

def local_parts(predictor,original,masks,landmarks):
    h,w=original.shape[:2];whole=masks['eyewear'];b=v2.bbox(whole);rad=max(16,round(.09*max(b[2]-b[0],b[3]-b[1]))); anchors=[]
    for n,lm in landmarks.items():
        if 'hinge_xy_px' in lm:anchors.append(('hinge',n,lm['hinge_xy_px']))
    for name in ('lens_image_left','lens_image_right'):
        if name in masks:
            bb=v2.bbox(masks[name]); anchors.append(('nose_pad',name,[bb[2]-1 if name.endswith('left') else bb[0],round(bb[1]+.55*(bb[3]-bb[1]))]))
    accepted=[]; notes=[]
    for kind,name,(x,y) in anchors:
        x,y=int(x),int(y);x0,y0=max(0,x-rad),max(0,y-rad);x1,y1=min(w,x+rad),min(h,y+rad)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'crop.png';Image.fromarray(original[y0:y1,x0:x1]).save(p);predictor.set_image(str(p))
            candidates=infer_masks(predictor,p,'eyeglass hinge' if kind=='hinge' else 'eyeglass nose pad',(y1-y0,x1-x0))
        valid=[]
        for c in candidates:
            m=np.zeros((h,w),bool);m[y0:y1,x0:x1]=c
            ok,reason=small_gate(m,whole,(x,y),kind)
            if ok:valid.append(m)
            else:notes.append({'kind':kind,'anchor':name,'status':reason})
        if len(valid)==1 and not any(v2.iou(valid[0],m)>.3 for _,_,m in accepted):accepted.append((kind,name,valid[0]))
        else:notes.append({'kind':kind,'anchor':name,'status':'missing_or_ambiguous','valid_count':len(valid)})
    return accepted,notes

def fuse_group(observations):
    # No absolute size without independent calibration and confirmed exact SKU. No uncalibrated averaging across views.
    metrics=defaultdict(list)
    for o in observations:
        if not o.get('identity_confirmed') or not o.get('orientation'):continue
        for key,val in o.get('projected_mm',{}).items():
            side=v3.side_label(key,o['orientation'])
            if not side:continue
            for dim in ('projected_width_mm','projected_height_mm'):
                x=val.get(dim)
                if isinstance(x,(float,int)) and math.isfinite(x) and x>0:metrics[side+'_lens_'+dim].append((o['image'],float(x)))
    out={}; conflicts={}
    for k,vals in metrics.items():
        if len({a for a,_ in vals})<2:continue
        nums=np.array([v for _,v in vals]);med=float(np.median(nums));spread=float(nums.max()-nums.min())
        if spread>max(.75,.025*med):conflicts[k]={'spread_mm':spread,'observations':vals};continue
        out[k]={'median_mm':med,'spread_mm':spread,'observations':vals,'status':'calibrated_planar_consensus_not_ground_truth'}
    return {'status':'planar_consensus_candidate' if out else 'no_supported_metric_fusion','projected_consensus':out,'conflicts':conflicts,'physical_3d_measurements_mm':None}

def save_candidate(folder,name,mask,anatomical=None,source='hybrid geometry'):
    fn='candidate_'+name+'.png';Image.fromarray(mask.astype('uint8')*255).save(folder/fn)
    return {'component':name,'mask_file':fn,'anatomical_label_candidate':anatomical,'source':source,'status':'draft_not_training_ground_truth',**v2.shape_stats(mask),'polygon_candidate':v2.polygon_candidate(mask)}

def process_image(root,row,predictor,folder,meta=None,local=True):
    meta=meta or {};path=root/row['image'];im=np.array(Image.open(path).convert('RGB'));shape=im.shape[:2];empty=np.zeros(shape,bool);issues=[]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('image hash differs from manifest')
    predictor.set_image(str(path))
    if infer_masks(predictor,path,'person',shape):raise ValueError('person detected; isolate product')
    sam={k:infer_masks(predictor,path,prompt,shape) for k,prompt in PROMPTS.items()}
    if len(sam['eyewear'])!=1:raise ValueError('missing or ambiguous whole eyewear')
    drafts={k:v1.load_mask(root/'draft_masks'/path.stem/(k+'.png'),shape,issues) for k in ('frames','lenses','legs')}
    whole=sam['eyewear'][0]; frame=v1.union(sam['frame'],shape)
    # Existing detector lens is primary; SAM lens is separate fallback, not proof.
    lens=drafts['lenses'] if drafts['lenses'] is not None else v1.union(sam['lens'],shape)
    leg=drafts['legs'] if drafts['legs'] is not None else empty
    initial,_,_,_,flags=v1.geometry(whole,frame,lens,leg,sam['temple'],sam['bridge'])
    if not all('lens_'+k in initial for k in ('image_left','image_right')) and sam['lens']:
        alt,_,_,_,alt_flags=v1.geometry(whole,frame,v1.union(sam['lens'],shape),leg,sam['temple'],sam['bridge'])
        if all('lens_'+k in alt for k in ('image_left','image_right')):
            initial,flags=alt,alt_flags+['sam_lens_fallback_unverified']
    second=v2.solve(initial,{});masks=second['accepted']
    if 'eyewear' not in masks:raise ValueError('geometry rejected silhouette')
    third=v3.solve(masks,second,meta)
    masks={o['component']:o['mask'] for o in third['objects']}; annotations=[];overlay=im.copy()
    for o in third['objects']:
        n=o['component'];m=o['mask'];annotations.append(save_candidate(folder,n,m,o['anatomical_label_candidate']))
        if n!='eyewear':overlay[m]=(.6*overlay[m]+.4*np.array([45,205,120] if n.startswith('lens') else [220,110,60])).astype('uint8')
    aperture_info={}
    for side,(m,info) in third['apertures'].items():
        aperture_info[side]=dict(info,not_visible_mask=True)
        if m is not None:
            fn='geometry_aperture_'+side+'.png';Image.fromarray(m.astype('uint8')*255).save(folder/fn);aperture_info[side]['mask_file']=fn
    notes=[]
    if local:
        try:small,notes=local_parts(predictor,im,masks,third['landmarks'])
        except Exception as exc:small=[];notes=[{'status':'local_inference_failed','error':str(exc)}]
        for i,(kind,anchor,m) in enumerate(small):
            # Never give an anatomical label on the basis of crop location alone.
            annotations.append(save_candidate(folder,kind+'_local_'+str(i),m,None,'SAM3 local crop + size/anchor/containment gates'))
            overlay[m]=(.35*overlay[m]+.65*np.array([255,30,200])).astype('uint8')
    for img,name in [(im,'original_preview.jpg'),(overlay,'overlay.jpg')]:
        preview=Image.fromarray(img);preview.thumbnail((1200,900));preview.save(folder/name,quality=92)
    coverage={c:'not_resolved_or_not_visible' for c in CLASSES}
    for o in annotations:
        if o['anatomical_label_candidate'] in coverage:coverage[o['anatomical_label_candidate']]='draft_candidate'
    return {'class_coverage':coverage,'version':VERSION,'image':row['image'],'candidate_group':row['candidate_group'],'status':'draft_not_training_ready','view_candidate':view_candidate(masks),'orientation':third['orientation'],'identity_confirmed':v3.truth(meta.get('identity_confirmed')) and str(meta.get('confirmed_group',''))==row['candidate_group'] and bool(str(meta.get('identity_evidence','')).strip()),'objects':annotations,'apertures':aperture_info,'rim_topology':third['topology'],'landmarks':third['landmarks'],'pixel_measurements':third['measurements'],'projected_mm':third['metric'],'physical_measurements_mm':None,'small_part_notes':notes,'flags':issues+flags+second['flags'],'rejected':second['rejected']+third['rejected']}

def run(root,selection,predictor,out,metadata_csv=None,local=True,provenance=None):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True);meta=v3.load_meta(metadata_csv)
    if selection.empty:raise ValueError('No eligible multi-image groups')
    if selection.image.map(lambda p:Path(p).stem).duplicated().any():raise ValueError('Duplicate output stems')
    lock={'version':VERSION,'selection':selection.to_dict('records'),'metadata':meta,'local':bool(local),'dataset_root':str(root.resolve()),'model_provenance':provenance}
    lock_path=out/'run_config.json'
    if lock_path.exists() and json.loads(lock_path.read_text())!=lock:raise ValueError('Run settings changed: use new output directory')
    if not lock_path.exists():dump(lock_path,lock)
    rows=[];groups=defaultdict(list);coco={'info':{'description':'Neutral draft masks, not training ground truth'},'images':[],'annotations':[],'categories':[]};cats={}
    for idx,row in enumerate(selection.to_dict('records'),1):
        if row['split']!='train' or not str(row['image']).startswith('images/train/') or '..' in Path(row['image']).parts:raise ValueError('non-training image prohibited')
        key=Path(row['image']).stem;folder=out/key;folder.mkdir(exist_ok=True);file=folder/'annotations.json';rr={'image':row['image'],'candidate_group':row['candidate_group'],'folder':key}
        try:
            # Resume only within a fixed run with identical selection/metadata/settings; caller locks these.
            if not file.exists():
                for stale in folder.glob('candidate_*.png'):stale.unlink()
                for stale in folder.glob('geometry_aperture_*.png'):stale.unlink()
            a=json.loads(file.read_text()) if file.exists() else process_image(root,row,predictor,folder,meta.get(row['image']),local)
            if not file.exists():dump(file,a)
            rr.update(status=a['status'],masks=len(a['objects']),view=a['view_candidate']['candidate'],side_specific=sum((o['anatomical_label_candidate'] or '').startswith(('left_','right_')) for o in a['objects']),small_parts=sum('_local_' in o['component'] for o in a['objects']))
            groups[row['candidate_group']].append({k:a[k] for k in ('image','view_candidate','orientation','identity_confirmed','projected_mm')})
            shape=a['objects'][0]['rle']['size'];coco['images'].append({'id':idx,'file_name':row['image'],'height':shape[0],'width':shape[1]})
            for o in a['objects']:
                n=o['component'];cat=cats.setdefault(n,len(cats)+1);x,y,x1,y1=o['bbox_xyxy_exclusive'];coco['annotations'].append({'id':len(coco['annotations'])+1,'image_id':idx,'category_id':cat,'segmentation':o['rle'],'bbox':[x,y,x1-x,y1-y],'area':o['area_px'],'iscrowd':0,'status':'draft_not_training_ground_truth'})
        except Exception as e:rr.update(status='error_or_rejected',error=str(e));dump(folder/'error.json',rr)
        rows.append(rr);pd.DataFrame(rows).to_csv(out/'quality_report.csv',index=False);print(idx,'/',len(selection),key[:8],rr['status'],flush=True)
    coco['categories']=[{'id':i,'name':n} for n,i in cats.items()];dump(out/'draft_neutral_coco_rle.json',coco)
    group_report={k:{'observations':v,'view_candidates':dict(Counter(o['view_candidate']['candidate'] for o in v)),'fusion':fuse_group(v)} for k,v in groups.items()};dump(out/'multiview_groups.json',group_report)
    summary={'images_attempted':len(rows),'images_completed':sum(r['status']=='draft_not_training_ready' for r in rows),'images_failed_or_rejected':sum(r['status']!='draft_not_training_ready' for r in rows),'candidate_masks':sum(r.get('masks',0) for r in rows),'local_small_part_candidates':sum(r.get('small_parts',0) for r in rows),'side_specific_candidates':sum(r.get('side_specific',0) for r in rows),'candidate_groups':len(groups),'groups_with_2_or_more_images':sum(len(v)>=2 for v in groups.values()),'groups_with_planar_consensus':sum(bool(v['fusion']['projected_consensus']) for v in group_report.values()),'verified_annotations':0,'training_labels_exported':0};dump(out/'summary.json',summary);return summary

def audit_v3(src,out):
    """Offline regression on actual V3 masks. No fresh model inference or new multi-view data."""
    src=Path(src);out=Path(out);out.mkdir(exist_ok=False,parents=True);rows=[];verified=0
    for p in sorted(src.glob('*/annotations.json')):
        a=json.loads(p.read_text());masks={}
        for o in a['objects']:
            m=v2.read_mask(p.parent/o['mask_file']);r=o['rle'];counts=r['counts'];reconstructed=np.repeat(np.arange(len(counts))%2,counts).reshape(r['size'],order='F').astype(bool)
            if not np.array_equal(m,reconstructed):raise ValueError('RLE mismatch')
            verified+=1;masks[o['component']]=m
        view=view_candidate(masks);rows.append({'image':a['image'],'candidate_masks':len(masks),'view_candidate':view['candidate'],'orientation_confirmed':bool(a['orientation']),'small_part_candidates':0})
    pd.DataFrame(rows).to_csv(out/'v3_regression.csv',index=False)
    g=json.loads((src/'multiview_groups.json').read_text())['groups'];summary={'images':len(rows),'exact_rle_roundtrips':verified,'view_candidates':dict(Counter(r['view_candidate'] for r in rows)),'groups':len(g),'groups_with_multiple_images':sum(len(v)>1 for v in g.values()),'orientation_confirmed':sum(r['orientation_confirmed'] for r in rows),'verified_annotations':0,'fresh_model_inference':False};dump(out/'summary.json',summary);return summary
