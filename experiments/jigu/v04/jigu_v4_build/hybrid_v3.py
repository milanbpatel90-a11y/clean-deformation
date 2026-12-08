"""V3 topology and landmark screening. All outputs are draft candidates."""
from pathlib import Path
import json, math, shutil
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from hybrid_v2 import area,bbox,iou,inside,border,components,holes,read_mask,shape_stats,polygon_candidate,dilate,lens_check,centerline
VERSION='3.0.0'
NEUTRAL=['eyewear','frame_candidate','lens_image_left','lens_image_right','rim_image_left','rim_image_right','bridge_candidate','temple_candidate_0','temple_candidate_1']
def truth(v): return str(v).strip().lower() in ('true','1','yes')
def orientation(meta):
    if not truth(meta.get('orientation_confirmed')) or not str(meta.get('orientation_evidence','')).strip():return None
    view=str(meta.get('view','')).lower(); mirror=str(meta.get('mirrored','')).lower()
    if view not in ('front','rear','left_side','right_side','top','oblique') or mirror not in ('true','false','1','0','yes','no'):return None
    return {'view':view,'mirrored':truth(mirror),'evidence':str(meta['orientation_evidence'])}
def side_label(side,ori):
    if not ori or ori['view'] not in ('front','rear'):return None
    return 'left' if (side=='image_left') ^ (ori['view']=='front') ^ ori['mirrored'] else 'right'
def boundary(m):return m & ~(cv2.erode(m.astype('uint8'),np.ones((3,3),np.uint8))>0)
def aperture_solver(seed,frame,whole):
    # Separate inferred aperture from original candidate mask.
    opts=[]
    if frame is not None:
        for h in holes(frame):
            ag=iou(seed,h); growth=(area(h)-area(seed))/max(1,area(seed))
            if ag>=.65 and abs(growth)<=.30 and not lens_check(h,whole,bbox(whole)) and 1-inside(h,whole)<=.02:opts.append((ag,h,growth))
    if opts:
        ag,m,growth=max(opts,key=lambda x:x[0]);return m,{'status':'closed_frame_aperture_candidate','seed_iou':ag,'area_change_fraction':growth}
    # Local, tightly bounded gap closing only on observed frame evidence.
    # This is an aperture hypothesis, never a filled visible lens label.
    if frame is not None:
        x,y,x1,y1=bbox(seed); w=x1-x; h=y1-y; pad=max(4,round(.12*max(w,h)))
        a,b=max(0,x-pad),max(0,y-pad);c,d=min(seed.shape[1],x1+pad),min(seed.shape[0],y1+pad)
        fr=frame[b:d,a:c]; se=seed[b:d,a:c]; wh=whole[b:d,a:c]
        for frac in (.005,.01,.02):
            radius=max(1,round(min(w,h)*frac)); kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
            closed=cv2.morphologyEx(fr.astype('uint8'),cv2.MORPH_CLOSE,kernel)>0
            for hole in holes(closed):
                ag=iou(se,hole);growth=(area(hole)-area(se))/max(1,area(se));support=inside(boundary(hole),dilate(fr,2))
                if ag<.70 or abs(growth)>.25 or support<.90 or inside(hole,wh)<.98:continue
                proposal=np.zeros_like(seed);proposal[b:d,a:c]=hole
                if not lens_check(proposal,whole,bbox(whole)):
                    return proposal,{'status':'local_gap_closure_hypothesis','seed_iou':ag,'area_change_fraction':growth,'observed_boundary_support':support,'closing_radius_px':radius}
    fill=seed.copy()
    for h in holes(seed):
        if inside(h,whole)>=.99:fill|=h
    growth=(area(fill)-area(seed))/max(1,area(seed))
    if 0<growth<=.10 and not lens_check(fill,whole,bbox(whole)):return fill,{'status':'bounded_interior_fill_hypothesis','area_change_fraction':growth}
    return None,{'status':'unresolved_no_supported_aperture'}
def rim_topology(rim,ap):
    hs=holes(rim);ag=max((iou(h,ap) for h in hs),default=0.) if ap is not None else None
    support=inside(boundary(ap),dilate(rim,max(2,round((bbox(ap)[2]-bbox(ap)[0])*.015)))) if ap is not None else None
    return {'status':'closed_ring_geometry_candidate' if ag is not None and ag>=.85 and support>=.95 else 'open_or_unverified_rim','connected_regions':len(components(rim)),'enclosed_holes':len(hs),'aperture_iou':ag,'boundary_support':support}
def anchors(cl,frame,temples,whole):
    if cl.get('status')!='projected_centerline_candidate':return {'status':'centerline_unavailable'}
    if frame is None:return {'status':'no_frame_evidence'}
    b=bbox(whole);w=b[2]-b[0];rest=frame & ~dilate(temples,max(1,round(w*.003)))
    if not rest.any():return {'status':'no_frame_evidence'}
    dist=cv2.distanceTransform((~rest).astype('uint8'),cv2.DIST_L2,5);ends=cl['endpoints_xy_px'];ds=[float(dist[y,x]) for x,y in ends];j=int(np.argmin(ds))
    if ds[j]>.025*w or ds[1-j]<.10*w:return {'status':'ambiguous_endpoints','endpoint_distances_px':ds}
    return {'status':'geometric_hinge_endpoint_candidate','hinge_xy_px':ends[j],'tip_xy_px':ends[1-j],'endpoint_distances_px':ds,'physical_pivot_verified':False}
def load_meta(path):
    if not path:return {}
    df=pd.read_csv(path,keep_default_na=False)
    if df['image'].duplicated().any():raise ValueError('duplicate metadata image')
    return {str(r['image']):r.to_dict() for _,r in df.iterrows()}
def scale(meta,ori):
    if not ori or ori['view'] not in ('front','rear') or not truth(meta.get('confirmed_rectified_coplanar')) or not str(meta.get('reference_description','')).strip():return None
    try:px=float(meta['reference_px']);mm=float(meta['reference_mm'])
    except (ValueError,TypeError,KeyError):return None
    return mm/px if math.isfinite(px) and math.isfinite(mm) and px>0 and mm>0 else None

def solve(source,prior,meta=None):
    meta=meta or {};whole=source['eyewear'];frame=source.get('frame_candidate');ori=orientation(meta);view=prior['view'];aps={};landmarks={};topology={};obs=[];measure={};rejects=[]
    if not whole.any() or border(whole):raise ValueError('invalid silhouette')
    temples=np.zeros_like(whole)
    for n,m in source.items():
        if m.shape!=whole.shape or not m.any():raise ValueError('invalid mask '+n)
        if n.startswith('temple_candidate_'):temples|=m
    for n,m in source.items():
        label=None
        if n.startswith('lens_image_'):
            if lens_check(m,whole,bbox(whole)):rejects.append(n);continue
            side=n[5:];s=side_label(side,ori) if view=='front_like_unverified' else None;label=s+'_lens' if s else None
            ap,info=aperture_solver(m,frame,whole);aps[side]=(ap,info)
            b=bbox(m);measure[n]={'candidate_width_px':b[2]-b[0],'candidate_height_px':b[3]-b[1]}
            if ap is not None:
                b=bbox(ap);measure[n].update(aperture_width_px=b[2]-b[0],aperture_height_px=b[3]-b[1]);ys,xs=np.where(boundary(ap));pts=np.column_stack((xs,ys));landmarks[n+'_extrema']={k:pts[i].tolist() for k,i in [('min_x',xs.argmin()),('max_x',xs.argmax()),('min_y',ys.argmin()),('max_y',ys.argmax())]}
        elif n.startswith('rim_image_'):
            s=side_label(n[4:],ori) if view=='front_like_unverified' else None;label=s+'_rim' if s else None
        elif n=='bridge_candidate':label='bridge'
        elif n.startswith('temple_candidate_'):
            cl=prior['measurements'].get(n) or centerline(m);landmarks[n]=anchors(cl,frame,temples,whole);measure[n]={'centerline':cl,'physical_length_mm':None}
            field=n+'_side';s=str(meta.get(field,'')).lower()
            if ori and s in ('left','right') and str(meta.get(field+'_evidence','')).strip():label=s+'_temple'
        obs.append({'component':n,'anatomical_label_candidate':label,'status':'draft_v2_candidate_preserved','visibility':'unverified','mask':m})
    for label in ('left_temple','right_temple'):
        matches=[o for o in obs if o['anatomical_label_candidate']==label]
        if len(matches)>1:
            for o in matches:o['anatomical_label_candidate']=None;o['status']='ambiguous_duplicate_anatomical_assignment'
    for o in obs:
        n=o['component']
        if n.startswith('rim_image_'):
            ap,info=aps.get(n[4:],(None,{}));topology[n]=rim_topology(o['mask'],ap if info.get('status')=='closed_frame_aperture_candidate' else None)
    if all(k in aps and aps[k][0] is not None for k in ('image_left','image_right')):
        a,b=(bbox(aps[k][0]) for k in ('image_left','image_right'));gap=b[0]-a[2]
        if gap>=0:measure['aperture_pair']={'projected_interlens_gap_px':gap,'not_physical_bridge_width':True}
    sc=scale(meta,ori);metric={}
    if sc and view=='front_like_unverified':
        for side,(ap,info) in aps.items():
            if ap is not None and info['status']=='closed_frame_aperture_candidate':
                b=bbox(ap);metric[side]={'projected_width_mm':(b[2]-b[0])*sc,'projected_height_mm':(b[3]-b[1])*sc,'reference_description':meta['reference_description']}
    return {'objects':obs,'apertures':aps,'topology':topology,'landmarks':landmarks,'measurements':measure,'metric':metric,'orientation':ori,'view':view,'rejected':rejects}

def run(v2_dir,out_dir,original_root=None,metadata_csv=None,manifest_csv=None):
    v2=Path(v2_dir);out=Path(out_dir);out.mkdir(parents=True,exist_ok=False);meta=load_meta(metadata_csv);manifest=load_meta(manifest_csv)
    table=pd.read_csv(v2/'quality_report.csv');rows=[];coco={'info':{'description':'Neutral draft candidates; not training ground truth'},'images':[],'annotations':[],'categories':[{'id':i+1,'name':n} for i,n in enumerate(NEUTRAL)]};groups={}
    for idx,(_,row) in enumerate(table.iterrows(),1):
        rel=str(row['image']);key=str(row['folder']);folder=out/key;folder.mkdir();rr={'image':rel,'folder':key}
        try:
            if not rel.startswith('images/train/') or row['status']!='candidate_only_not_training_ready':raise ValueError('only completed training pilot records permitted')
            inp=v2/key;prior=json.loads((inp/'annotations.json').read_text());source={o['component']:read_mask(inp/o['mask_file']) for o in prior['objects']};result=solve(source,prior,meta.get(rel));shape=source['eyewear'].shape
            if original_root:
                with Image.open(Path(original_root)/rel) as im:original=np.array(im.convert('RGB'))
                if original.shape[:2]!=shape:raise ValueError('original image size mismatch')
            else:original=np.full((*shape,3),245,np.uint8);original[source['eyewear']]=[190,195,204]
            overlay=original.copy();obs=[];anns=[];apinfo={}
            for o in result['objects']:
                n=o['component'];m=o.pop('mask');fn='candidate_'+n+'.png';Image.fromarray(m.astype('uint8')*255).save(folder/fn);st=shape_stats(m);poly=polygon_candidate(m);obs.append({**o,'mask_file':fn,**st,'polygon_candidate':poly})
                if n in NEUTRAL:
                    x,y,x1,y1=st['bbox_xyxy_exclusive'];anns.append({'image_id':idx,'category_id':NEUTRAL.index(n)+1,'segmentation':st['rle'],'bbox':[x,y,x1-x,y1-y],'area':st['area_px'],'iscrowd':0,'status':'draft_not_training_ground_truth'})
                if n!='eyewear':
                    col=(40,160,220) if n.startswith('lens') else (225,145,30) if n.startswith('rim') else (120,85,220) if n.startswith('temple') else (200,60,90);overlay[m]=(.5*overlay[m]+.5*np.array(col)).astype('uint8')
            for side,(m,info) in result['apertures'].items():
                apinfo[side]={**info,'not_visible_mask':True}
                if m is None:continue
                fn='geometry_aperture_'+side+'.png';Image.fromarray(m.astype('uint8')*255).save(folder/fn);apinfo[side].update(mask_file=fn,geometry=shape_stats(m));cs,_=cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(overlay,cs,-1,(255,255,255),max(1,shape[1]//600))
            for n,lm in result['landmarks'].items():
                if 'hinge_xy_px' in lm:
                    cv2.circle(overlay,tuple(lm['hinge_xy_px']),max(3,shape[1]//180),(255,40,40),-1);cv2.circle(overlay,tuple(lm['tip_xy_px']),max(3,shape[1]//180),(30,210,255),-1)
                cl=result['measurements'].get(n,{}).get('centerline',{})
                if 'path_xy_px' in cl:cv2.polylines(overlay,[np.array(cl['path_xy_px'],np.int32)],False,(255,255,255),max(1,shape[1]//600))
            im=Image.fromarray(overlay);im.thumbnail((1200,900));im.save(folder/'overlay.jpg',quality=92)
            ann={'version':VERSION,'image':rel,'status':'draft_not_training_ready','objects':obs,'apertures':apinfo,'rim_topology':result['topology'],'landmarks':result['landmarks'],'pixel_measurements':result['measurements'],'orientation':result['orientation'],'view':result['view'],'optional_projected_mm_estimates':result['metric'] or None,'physical_measurements_mm':None,'rejected':result['rejected'],'nose_pad_status':'unresolved','hinge_mask_status':'unresolved','overlay_basis':'original_photo' if original_root else 'mask_only'}
            (folder/'annotations.json').write_text(json.dumps(ann,allow_nan=False));coco['images'].append({'id':idx,'file_name':rel,'height':shape[0],'width':shape[1]})
            for a in anns:a['id']=len(coco['annotations'])+1;coco['annotations'].append(a)
            m=manifest.get(rel,{});product=str(m.get('product_group',m.get('product_id',''))).strip()
            if product:groups.setdefault(product,[]).append({'image':rel,'view':result['view'],'orientation':result['orientation'],'projected_mm':result['metric']})
            rr.update(status='draft_not_training_ready',candidate_masks=len(obs),apertures=sum(a[0] is not None for a in result['apertures'].values()),closed_apertures=sum(a[1]['status']=='closed_frame_aperture_candidate' for a in result['apertures'].values()),filled_hypotheses=sum(a[1]['status'] in ('bounded_interior_fill_hypothesis','local_gap_closure_hypothesis') for a in result['apertures'].values()),closed_rims=sum(t['status']=='closed_ring_geometry_candidate' for t in result['topology'].values()),side_specific_candidates=sum((o['anatomical_label_candidate'] or '').startswith(('left_','right_')) for o in obs),hinge_candidates=sum('hinge_xy_px' in v for v in result['landmarks'].values()),centerlines=sum(x.get('centerline',{}).get('status')=='projected_centerline_candidate' for x in result['measurements'].values()),polygon_candidates=sum(o['polygon_candidate']['status']=='draft_polygon_only' for o in obs),view=result['view'])
        except Exception as e:
            for p in folder.iterdir():
                if p.is_file():p.unlink()
            rr.update(status='error',error=str(e));(folder/'error.json').write_text(json.dumps(rr))
        rows.append(rr);pd.DataFrame(rows).to_csv(out/'quality_report.csv',index=False);print(key[:8],rr['status'],flush=True)
    (out/'draft_neutral_coco_rle.json').write_text(json.dumps(coco));(out/'multiview_groups.json').write_text(json.dumps({'status':'grouped_observations_only_no_3d_fusion','groups':groups},indent=2));df=pd.DataFrame(rows)
    summary={'version':VERSION,'images_attempted':len(df),'images_completed':int((df.status=='draft_not_training_ready').sum()),'images_failed':int((df.status=='error').sum()),'verified_annotations':0,'training_labels_exported':0,'original_photos_available':bool(original_root),'product_groups':len(groups)}
    for k in ['candidate_masks','apertures','closed_apertures','filled_hypotheses','closed_rims','side_specific_candidates','hinge_candidates','centerlines','polygon_candidates']:summary[k]=int(df[k].fillna(0).sum()) if k in df else 0
    (out/'summary.json').write_text(json.dumps(summary,indent=2));return df,summary
