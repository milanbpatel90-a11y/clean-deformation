from pathlib import Path
import argparse,json,csv
import numpy as np,cv2
from PIL import Image
from collections import Counter
from engine import bbox,components,path_geometry,sha,dump
from landmarks72 import landmark,descriptor,match_views,snap_path

def loadmask(path,shape):
    m=np.asarray(Image.open(path).convert('L'))
    if m.shape!=shape or not np.isin(m,[0,255]).all():raise ValueError(f'invalid mask {path}')
    return m>0

def execute(root,out):
    root,out=Path(root),Path(out);out.mkdir(parents=True,exist_ok=False); (out/'overlays').mkdir();(out/'recovered_regions').mkdir()
    rows=list(csv.DictReader(open(root/'pilot.csv'))); old=json.loads((root/'baseline/results.json').read_text()); by={r['image_id']:r for r in old};assert len(rows)==len(by)==72 and len({r['image_id'] for r in rows})==72
    records=[];cv2.setNumThreads(2)
    for r in rows:
        i=r['image_id'];b=by[i]; assert all(r[k]==b[k] for k in ('image_sha256','product_group','category','catalog_view','split'))
        f=root/r['image']; assert sha(f)==r['image_sha256']; rgb=np.asarray(Image.open(f).convert('RGB'));shape=rgb.shape[:2]; masks={}
        for k,meta in b['mask_files'].items():
            f=root/'baseline/images'/i/meta['file'];assert sha(f)==meta['sha256'];m=loadmask(f,shape);assert m.sum()==meta['pixels'];masks[k]=m
        frames,lenses,legs=[loadmask(root/'teachers'/i/f'gd_{k}.png',shape) for k in ('frames','lenses','legs')]
        for k in ('frames','lenses','legs'):assert sha(root/'teachers'/i/f'gd_{k}.png')==b['teacher_hashes'][k]
        view=b['route']['view'];anchor=b['adaptive'].get('side_anchor'); B=bbox(frames|lenses|legs); span=B[2]-B[0] if B else shape[1]; context={'span':span,'frame_distance':cv2.distanceTransform((~frames).astype('uint8'),cv2.DIST_L2,5) if frames.any() else np.full(shape,np.inf,np.float32)}
        paths={k:(v['centerline_xy'],masks[k],'v71_preserved') for k,v in b['geometry'].items() if k.startswith('temple_region_')}
        if view in ('side','oblique') and (view!='side' or anchor) and any('path_sampling_outside_mask' in x for x in b['flags']) and 'geometry_support_only' in masks:
            cs=components(masks['geometry_support_only'],max(12,int(np.prod(shape)*.00015)))
            if view=='side':cs=[c for c in cs if bbox(c)[2]-bbox(c)[0]>=.20*shape[1]]
            if len(cs)<=2:
                for j,c in enumerate(cs,1):
                    name=f'temple_region_{j}'
                    if name in paths or any((c&m).any() for _,m,_ in paths.values()):continue
                    if not any(x==name+':path_sampling_outside_mask' for x in b['flags']):continue
                    g,_=path_geometry(c)
                    if not g or (c&legs).sum()/c.sum()<.35:continue
                    if (c&masks['temple_visible_union']).sum()/c.sum()<.35:continue
                    xy,n=snap_path(g['centerline_xy'],c)
                    if xy is None or not n:continue
                    lm,oriented=landmark(xy,c,frames,legs,view,anchor,context)
                    if oriented is None:continue
                    paths[name]=(xy.tolist(),c,'raster_recovery'); target=out/'recovered_regions'/f'{i}_{name}.png'; Image.fromarray(c.astype('uint8')*255).save(target)
        items=[]; vis=rgb.copy()
        for name,(xy,mask,source) in paths.items():
            assert np.all(mask[np.asarray(xy)[:,1].astype(int),np.asarray(xy)[:,0].astype(int)])
            lm,oriented=landmark(xy,mask,frames,legs,view,anchor,context); pts=np.asarray(xy if oriented is None else oriented)
            desc=descriptor(rgb,mask,pts) if oriented is not None else None
            rec={'region':name,'source':source,'landmarks':lm,'descriptor':desc,'centerline_xy':pts.tolist(),'support_mask_sha256':sha(root/'baseline/images'/i/b['mask_files'][name]['file']) if source=='v71_preserved' else sha(out/'recovered_regions'/f'{i}_{name}.png')};items.append(rec)
            cv2.polylines(vis,[np.rint(pts).astype('int32')],False,(0,180,255),4,cv2.LINE_AA)
            for key,col in [('hinge',(255,45,45)),('ear_tip',(20,180,60)),('bend',(170,45,255))]:
                if lm[key]:
                    q=tuple(np.rint(lm[key]['xy']).astype(int));cv2.circle(vis,q,13,col,-1,cv2.LINE_AA);cv2.circle(vis,q,14,(255,255,255),2,cv2.LINE_AA)
        rec={**{k:r[k] for k in ('image_id','image_sha256','product_group','category','catalog_view','split')},'route':b['route'],'landmark_paths':items,'baseline_path_count':sum(k.startswith('temple_region_') for k in b['geometry']),'front_geometry':b['geometry'].get('front_projected'),'flags':b['flags'],'production_ready':False,'physical_mm':None}
        records.append(rec); im=Image.fromarray(vis);im.thumbnail((900,450));im.save(out/'overlays'/f'{i}.jpg',quality=91)
        print(i,view,len(items),sum(x['landmarks']['hinge'] is not None for x in items),flush=True)
    groups={}
    for g in sorted({r['product_group'] for r in records}):
        z=[r for r in records if r['product_group']==g];s=[r for r in z if r['route']['view']=='side'];o=[r for r in z if r['route']['view']=='oblique']; matches=[]
        for a in s:
            for b in o:
                m=match_views(a['landmark_paths'],b['landmark_paths']);matches.append({'side_image_id':a['image_id'],'oblique_image_id':b['image_id'],**m})
        groups[g]={'cross_view_pair_attempts':matches,'front_landmark_correspondence':'not_established','calibration_status':'blocked_no_metric_camera_calibration','anatomical_side':None,'deformation_inputs_mm':None,'production_ready':False,'glb_export_allowed':False}
    allpaths=[p for r in records for p in r['landmark_paths']]; summary={'images':len(records),'products':len(groups),'baseline_paths':sum(r['baseline_path_count'] for r in records),'paths':len(allpaths),'raster_recovered_paths':sum(p['source']=='raster_recovery' for p in allpaths),'oriented_paths':sum(p['landmarks']['status']=='oriented_visible_path_candidate' for p in allpaths),'hinge_contact_candidates':sum(p['landmarks']['hinge'] is not None for p in allpaths),'tip_cap_candidates':sum(p['landmarks']['ear_tip'] is not None for p in allpaths),'bend_candidates':sum(p['landmarks']['bend'] is not None for p in allpaths),'pair_attempt_status_counts':dict(Counter(m['status'] for g in groups.values() for m in g['cross_view_pair_attempts'])),'appearance_hypothesis_matches':sum(len(m['matches']) for g in groups.values() for m in g['cross_view_pair_attempts']),'verified_landmarks':0,'verified_correspondences':0,'calibrated_products':0,'production_approved':0,'fresh_benchmark':False,'segmentation_masks_unchanged':True}
    for v in ('side','oblique'):
        z=[r for r in records if r['route']['view']==v];summary[v]={'images':len(z),'path_images':sum(bool(r['landmark_paths']) for r in z),'two_path_images':sum(len(r['landmark_paths'])==2 for r in z),'paths':sum(len(r['landmark_paths']) for r in z)}
    dump(out/'results.json',records);dump(out/'product_landmarks.json',groups);dump(out/'summary.json',summary);print(json.dumps(summary,indent=2));return summary
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root');a.add_argument('out');args=a.parse_args();execute(args.root,args.out)
