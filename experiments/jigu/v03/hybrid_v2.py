"""Jigu Hybrid V2: conservative post-processing of V1 candidate masks.
No model inference, no anatomical side claims, no training labels or certification.
"""
from pathlib import Path
import hashlib, json, math, shutil, tempfile, argparse
import numpy as np
import pandas as pd
import cv2
from PIL import Image, ImageOps
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

VERSION='2.0.0'
THRESHOLDS={'lens_outside_max':0.05,'lens_aperture_iou_min':0.65,'temple_iou_max':0.20,'temple_containment_max':0.35,'polygon_raster_iou_min':0.98}

def area(m): return int(np.count_nonzero(m))
def bbox(m):
    p=cv2.findNonZero(m.astype(np.uint8));
    if p is None: return None
    x,y,w,h=cv2.boundingRect(p); return [x,y,x+w,y+h]
def iou(a,b): return area(a&b)/max(1,area(a|b))
def inside(a,b): return area(a&b)/max(1,area(a))
def border(m): return bool(m[0,:].any() or m[-1,:].any() or m[:,0].any() or m[:,-1].any())
def union(ms,shape): return np.logical_or.reduce(ms) if ms else np.zeros(shape,bool)
def dilate(m,r):
    r=max(1,int(r)); return cv2.dilate(m.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0

def components(m):
    n,l,stats,_=cv2.connectedComponentsWithStats(m.astype('uint8'),connectivity=8)
    ids=sorted((i for i in range(1,n) if stats[i,4]>=8),key=lambda i:stats[i,4],reverse=True)
    return [l==i for i in ids[:30]]

def holes(frame):
    # Enclosed holes only. No morphological closing or synthetic ring filling.
    return [m for m in components(~frame) if not border(m)]

def read_mask(path):
    with Image.open(path) as im: return np.asarray(im.convert('L'))>127

def rle(m):
    flat=m.astype('uint8').ravel(order='F'); edges=np.flatnonzero(np.diff(flat))+1
    counts=np.diff(np.r_[0,edges,len(flat)]).tolist()
    if flat[0]: counts.insert(0,0)
    return {'size':list(m.shape),'counts':counts}

def shape_stats(m):
    x0,y0,x1,y1=bbox(m); ys,xs=np.where(m)
    contours,h=cv2.findContours(m.astype('uint8'),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    return {'bbox_xyxy_exclusive':[x0,y0,x1,y1],'width_px':x1-x0,'height_px':y1-y0,'area_px':area(m),'centroid_xy_px':[float(xs.mean()),float(ys.mean())], 'contours':[{'xy_px':cv2.approxPolyDP(c,.5,True).reshape(-1,2).tolist(),'parent':int(h[0,i,3])} for i,c in enumerate(contours)],'rle':rle(m)}

def polygon_candidate(m):
    # YOLO's ordinary polygon format cannot encode holes/disconnected components faithfully.
    cs,h=cv2.findContours(m.astype('uint8'),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if len(cs)!=1 or h is None or h[0,0,2]!=-1: return {'status':'not_representable_as_single_polygon'}
    p=cv2.approxPolyDP(cs[0],.5,True).reshape(-1,2)
    if len(p)<3: return {'status':'degenerate_polygon'}
    raster=np.zeros(m.shape,np.uint8);cv2.fillPoly(raster,[p.astype(np.int32)],1)
    agreement=iou(m,raster>0)
    if agreement<THRESHOLDS['polygon_raster_iou_min']: return {'status':'low_raster_fidelity','raster_iou':agreement}
    height,width=m.shape
    return {'status':'draft_polygon_only','raster_iou':agreement,'xy_normalized':(p/np.array([width,height])).tolist()}

def centerline(m):
    # Compute longest shortest path between skeleton endpoints; no hidden portion inferred.
    x0,y0,x1,y1=bbox(m); crop=m[y0:y1,x0:x1]
    sk=skeletonize(np.pad(crop,1))[1:-1,1:-1]
    ys,xs=np.where(sk); n=len(xs)
    if n<3: return {'status':'too_short'}
    ids=np.full(sk.shape,-1,dtype=np.int32);ids[ys,xs]=np.arange(n)
    a=[];b=[];w=[]
    for dy,dx in [(0,1),(1,-1),(1,0),(1,1)]:
        yy=ys+dy;xx=xs+dx; ok=(yy>=0)&(yy<sk.shape[0])&(xx>=0)&(xx<sk.shape[1]); u=np.flatnonzero(ok);v=ids[yy[ok],xx[ok]]; good=v>=0;u=u[good];v=v[good]
        if dx and dy: # omit diagonal shortcuts where an orthogonal skeleton route exists
            good=~(sk[ys[u],xs[u]+dx]|sk[ys[u]+dy,xs[u]])
            u,v=u[good],v[good]
        a.extend(u.tolist());b.extend(v.tolist());w.extend([math.hypot(dx,dy)]*len(u))
    graph=coo_matrix((w+w,(a+b,b+a)),shape=(n,n)).tocsr(); deg=np.diff(graph.indptr); ends=np.flatnonzero(deg==1)
    if len(ends)<2 or len(ends)>40: return {'status':'ambiguous_skeleton','endpoint_count':int(len(ends))}
    dist,pre=dijkstra(graph,directed=False,indices=ends,return_predecessors=True)
    sub=dist[:,ends]; scores=np.where(np.isfinite(sub),sub,-1); i,j=np.unravel_index(np.argmax(scores),scores.shape)
    if scores[i,j]<=0: return {'status':'disconnected_skeleton'}
    target=int(ends[j]); start=int(ends[i]); path=[target]
    while path[-1]!=start:
        q=int(pre[i,path[-1]])
        if q<0 or len(path)>n: return {'status':'path_error'}
        path.append(q)
    path=path[::-1]; xy=np.column_stack([xs[path]+x0,ys[path]+y0]); ratio=len(path)/n
    if ratio<.75 or len(ends)>8: return {'status':'branched_or_disconnected','endpoint_count':int(len(ends)),'path_fraction':ratio}
    # Full path for actual projected length; compressed path for storage and drawing.
    poly=cv2.approxPolyDP(xy.astype(np.float32).reshape(-1,1,2),1.0,False).reshape(-1,2).tolist()
    return {'status':'projected_centerline_candidate','length_px':float(scores[i,j]),'path_fraction':ratio,'endpoint_count':int(len(ends)),'endpoints_xy_px':[xy[0].tolist(),xy[-1].tolist()],'path_xy_px':poly}

def lens_check(m,whole,wb):
    if not m.any(): return ['empty_lens']
    w=wb[2]-wb[0]; h=wb[3]-wb[1]; b=bbox(m); mw=b[2]-b[0]; mh=b[3]-b[1]; reasons=[]
    if border(m): reasons.append('touches_image_border')
    if 1-inside(m,whole)>THRESHOLDS['lens_outside_max']: reasons.append('lens_outside_silhouette')
    if not .015<=area(m)/(w*h)<=.48: reasons.append('lens_area_implausible')
    if not .45<=mw/max(mh,1)<=3: reasons.append('lens_aspect_implausible')
    cs=components(m)
    if not cs or inside(m,cs[0])<.98: reasons.append('lens_disconnected')
    return reasons

def solve(source, prior):
    whole=source['eyewear']; shape=whole.shape; wb=bbox(whole); flags=[]; rejected=[]; accepted={}; evidence={}; measurements={}; diagnostics={}
    def add(name,m,why): accepted[name]=m; evidence[name]=why
    def reject(name,why,**extra): rejected.append({'component':name,'reasons':why,**extra})
    if wb is None or border(whole):
        return {'accepted':{},'evidence':{},'measurements':{},'rejected':[{'component':'eyewear','reasons':['missing_or_border_touching_silhouette']}],'flags':['unusable_silhouette'],'view':'undetermined','diagnostics':{}}
    bw=wb[2]-wb[0]; add('eyewear',whole,'V1 SAM3 silhouette'); measurements['projected_eyewear_width_px']=bw
    frame=source.get('frame_candidate'); aperture=[]
    if frame is not None and frame.any():
        if inside(frame,dilate(whole,max(1,round(bw*.005))))>=.95:
            add('frame_candidate',frame,'Observed V1 SAM3 frame, not certified structural frame'); aperture=holes(frame)
        else: reject('frame_candidate',['frame_outside_silhouette'])
    else: flags.append('frame_missing')
    pair={}
    for side in ['image_left','image_right']:
        name='lens_'+side; seed=source.get(name)
        if seed is None: reject(name,['no_v1_lens_candidate']);continue
        before=1-inside(seed,whole); options=[(iou(seed,h),h) for h in aperture if not lens_check(h,whole,wb)]
        best=max(options,key=lambda v:v[0]) if options else None
        if best and best[0]>=THRESHOLDS['lens_aperture_iou_min']:
            m=best[1]; why='Enclosed frame aperture agreeing with V1 lens'; agreement=best[0]
        else: m=seed;why='V1 lens only; no confirmed enclosed aperture';agreement=None
        reasons=lens_check(m,whole,wb)
        diagnostics[name]={'v1_outside_fraction':before,'candidate_outside_fraction':1-inside(m,whole),'aperture_iou':agreement}
        if reasons: reject(name,reasons,**diagnostics[name]);continue
        pair[side]=(m,why,agreement)
    front=False
    if len(pair)==2:
        L,R=pair['image_left'][0],pair['image_right'][0];A,B=bbox(L),bbox(R); lw,lh=A[2]-A[0],A[3]-A[1];rw,rh=B[2]-B[0],B[3]-B[1]; gap=B[0]-A[2]
        front=(gap>=0 and gap<=.30*bw and abs((A[1]+A[3]-B[1]-B[3])/2)<=.22*max(lh,rh) and min(lw,rw)/max(lw,rw)>=.65 and min(lh,rh)/max(lh,rh)>=.65 and (B[2]-A[0])>=.55*bw)
        if not front: reject('lens_pair',['pair_geometry_invalid'])
    if front:
        for side,(m,why,ag) in pair.items():
            name='lens_'+side; add(name,m,why);b=bbox(m);measurements[name]={'projected_width_px':b[2]-b[0],'projected_height_px':b[3]-b[1],'aperture_iou':ag}
            if ag is None: flags.append(name+'_single_source')
        measurements['projected_interlens_gap_px']=gap
        # Keep only observed rim pixels near the actual lens boundary, not a generated ring.
        if 'frame_candidate' in accepted:
            f=accepted['frame_candidate'] & ~(L|R); rad=max(2,round(min(lw,rw)*.10)); dl,dr=dilate(L,rad),dilate(R,rad)
            for side,lens,near,other in [('image_left',L,dl,dr),('image_right',R,dr,dl)]:
                name='rim_'+side; old=source.get(name); rim=f&near&~other
                if old is not None: rim &= old
                if area(rim)>=max(8,.004*area(lens)):
                    add(name,rim,'Observed frame pixels within lens boundary neighborhood; incomplete rim possible')
                    # Boundary contact fraction, not rim correctness or thickness.
                    edge=lens & ~ (cv2.erode(lens.astype('uint8'),np.ones((3,3),np.uint8))>0)
                    measurements[name]={'boundary_near_observed_rim_fraction':inside(edge,dilate(rim,max(2,round(rad*.25))))}
                    flags.append(name+'_topology_unverified')
                else: reject(name,['insufficient_observed_rim_pixels'])
            old=source.get('bridge_candidate'); region=np.zeros(shape,bool); y0=max(0,min(A[1],B[1])); y1=min(shape[0],int(min(A[3],B[3])));region[y0:y1,A[2]:B[0]]=True
            if old is not None:
                bridge=old & f & region
                if area(bridge)>=8 and inside(old,region)>=.35:
                    add('bridge_candidate',bridge,'Observed frame and V1 bridge within interlens gap; partial geometry possible')
                else: reject('bridge_candidate',['bridge_not_supported_in_gap'])
            else: reject('bridge_candidate',['no_v1_bridge'])
    else:
        for side in pair: reject('lens_'+side,['no_valid_two_lens_pair'])
        for name in ['rim_image_left','rim_image_right','bridge_candidate']:
            if name in source: reject(name,['no_valid_two_lens_pair'])
    temples=[]
    for name,m in source.items():
        if not name.startswith('temple_candidate_'): continue
        reasons=[]
        if border(m): reasons.append('temple_touches_image_border')
        if inside(m,dilate(whole,max(1,round(bw*.005))))<.95: reasons.append('temple_outside_silhouette')
        if front: reasons.append('front_like_temple_projection_ambiguous')
        if reasons: reject(name,reasons);continue
        temples.append((name,m))
    # Record overlap even for quarantined front-view candidates.
    oldt=[(n,m) for n,m in source.items() if n.startswith('temple_candidate_')]
    conflicts=set()
    for i,(a,m) in enumerate(oldt):
        for b,n in oldt[i+1:]:
            ov=iou(m,n); co=max(inside(m,n),inside(n,m));diagnostics[a+'__'+b]={'iou':ov,'max_containment':co}
            if ov>THRESHOLDS['temple_iou_max'] or co>THRESHOLDS['temple_containment_max']: conflicts.update([a,b])
    for name,m in temples:
        if name in conflicts: reject(name,['ambiguous_overlapping_temple_candidates']);continue
        add(name,m,'V1 SAM3 temple + Glasses Detector agreement, overlap screened')
        cl=centerline(m);measurements[name]=cl
        if cl['status']!='projected_centerline_candidate': flags.append(name+'_centerline_unavailable');continue
        # A hinge endpoint candidate is only permitted if an independently observed frame remainder supports one end.
        if 'frame_candidate' in accepted:
            rest=accepted['frame_candidate'] & ~dilate(union([v for _,v in oldt],shape),max(1,round(bw*.003)))
            if rest.any():
                dist=cv2.distanceTransform((~rest).astype('uint8'),cv2.DIST_L2,5)
                ends=cl['endpoints_xy_px']; ds=[float(dist[y,x]) for x,y in ends]; j=int(np.argmin(ds))
                if ds[j]<=.025*bw and ds[1-j]>=.10*bw:
                    cl['hinge_endpoint_candidate_xy_px']=ends[j];cl['tip_endpoint_candidate_xy_px']=ends[1-j];cl['hinge_status']='geometric_endpoint_candidate_not_verified'
        if 'hinge_status' not in cl: cl['hinge_status']='unknown'
    if conflicts: flags.append('v1_temple_overlap_conflict')
    # Do not infer anatomical left/right or precise camera pose from image locations.
    view='front_like_unverified' if front else ('side_or_oblique_unverified' if any(n.startswith('temple_candidate_') for n in accepted) else 'undetermined')
    flags+=['anatomical_side_unknown','nose_pad_not_validated','hinge_mask_not_validated','no_independent_ground_truth','not_training_ready']
    return {'accepted':accepted,'evidence':evidence,'measurements':measurements,'rejected':rejected,'flags':flags,'view':view,'diagnostics':diagnostics}

def projected_mm(measurements,view,cal):
    # Optional external reference; requires explicit user-confirmed same-plane rectification.
    if not cal or view!='front_like_unverified': return None
    if str(cal.get('confirmed_rectified_coplanar','')).lower() not in ('true','1','yes'): return None
    try: px=float(cal['reference_px']); mm=float(cal['reference_mm'])
    except (KeyError,ValueError,TypeError): return None
    if not (math.isfinite(px) and math.isfinite(mm) and px>0 and mm>0 and str(cal.get('reference_description','')).strip()): return None
    scale=mm/px; out={'mm_per_px':scale,'reference_description':str(cal['reference_description']),'status':'user_supplied_scale_projected_estimates_not_verified'}
    # Only planar lens dimensions and interlens gap. Never use whole silhouette or temples as true physical lengths.
    for side in ['image_left','image_right']:
        k='lens_'+side
        if k in measurements: out[k]={'projected_width_mm':measurements[k]['projected_width_px']*scale,'projected_height_mm':measurements[k]['projected_height_px']*scale}
    if 'projected_interlens_gap_px' in measurements: out['projected_interlens_gap_mm']=measurements['projected_interlens_gap_px']*scale
    return out

def overlay_image(source,accepted,measurements,original=None):
    shape=source['eyewear'].shape
    im=np.full((*shape,3),245,np.uint8) if original is None else original.copy()
    if original is None: im[source['eyewear']]=[190,195,204]
    colors={'frame_candidate':(110,110,110),'lens_image_left':(28,143,210),'lens_image_right':(25,175,145),'rim_image_left':(245,160,40),'rim_image_right':(225,120,40),'bridge_candidate':(200,45,95),'temple_candidate_0':(105,85,220),'temple_candidate_1':(60,185,80)}
    for name,m in accepted.items():
        if name=='eyewear':continue
        col=colors.get(name,(120,120,120));im[m]=(.4*im[m]+.6*np.array(col)).astype('uint8')
        cs,_=cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(im,cs,-1,col,max(1,shape[1]//1200))
    for name,v in measurements.items():
        if isinstance(v,dict) and 'path_xy_px' in v:
            cv2.polylines(im,[np.array(v['path_xy_px'],np.int32)],False,(255,255,255),max(1,shape[1]//600))
    return Image.fromarray(im)

def run(v1_dir,out_dir,original_root=None,calibration_csv=None):
    v1_dir=Path(v1_dir);out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=False)
    if v1_dir.resolve()==out_dir.resolve(): raise ValueError('Output must differ from input')
    table=pd.read_csv(v1_dir/'quality_report.csv'); rows=[]; calmap={}
    if calibration_csv:
        caldf=pd.read_csv(calibration_csv,keep_default_na=False)
        if caldf['image'].duplicated().any():raise ValueError('Duplicate calibration image')
        calmap={str(r['image']):r.to_dict() for _,r in caldf.iterrows()}
    for _,row in table.iterrows():
        rel=str(row['image']);key=str(row['folder']); folder=out_dir/key;folder.mkdir()
        base={'image':rel,'folder':key,'v1_mask_count':int(row['mask_count'])}
        try:
            if not rel.startswith('images/train/'):raise ValueError('Training-only pilot; refusing non-train input')
            inp=v1_dir/key; prior=json.loads((inp/'annotations.json').read_text());source={o['component']:read_mask(inp/o['mask_file']) for o in prior['objects']}
            if 'eyewear' not in source:raise ValueError('No V1 eyewear mask')
            shape=source['eyewear'].shape
            if any(m.shape!=shape for m in source.values()):raise ValueError('Mask dimensions mismatch')
            result=solve(source,prior);accepted=result.pop('accepted'); evidence=result.pop('evidence'); meas=result['measurements']; objects=[]
            for name,m in accepted.items():
                path=folder/('candidate_'+name+'.png');Image.fromarray(m.astype('uint8')*255).save(path)
                objects.append({'component':name,'mask_file':path.name,'source':evidence[name],**shape_stats(m),'polygon_candidate':polygon_candidate(m)})
            original=None
            if original_root:
                with Image.open(Path(original_root)/rel) as img:original=np.array(img.convert('RGB'))
                if original.shape[:2]!=shape:raise ValueError('Original image shape mismatch')
            overlay=overlay_image(source,accepted,meas,original); overlay.thumbnail((1200,900));overlay.save(folder/'overlay.jpg',quality=92)
            ann={'engine_version':VERSION,'image':rel,'image_shape_hw':list(shape),'status':'candidate_only_not_training_ready','physical_measurements_mm':None,'optional_projected_mm_estimates':projected_mm(meas,result['view'],calmap.get(rel)), 'objects':objects,'overlay_basis':'original_photo' if original is not None else 'mask_only_no_original_photo',**result}
            (folder/'annotations.json').write_text(json.dumps(ann,indent=2,allow_nan=False))
            (folder/'draft_polygons.json').write_text(json.dumps({'status':'not_yolo_training_labels','image':rel,'objects':[{'component':o['component'],**o['polygon_candidate']} for o in objects]},indent=2))
            rr={**base,'view':result['view'],'candidate_masks':len(accepted),'lens_pair':all('lens_'+s in accepted for s in ['image_left','image_right']),'temple_masks':sum(n.startswith('temple_candidate_') for n in accepted),'centerlines':sum(isinstance(v,dict) and v.get('status')=='projected_centerline_candidate' for v in meas.values()),'hinge_endpoint_candidates':sum(isinstance(v,dict) and 'hinge_endpoint_candidate_xy_px' in v for v in meas.values()),'rejected_components':len(result['rejected']),'status':ann['status'],'flags':';'.join(result['flags']),'rejections':';'.join(r['component']+':'+','.join(r['reasons']) for r in result['rejected'])}
        except Exception as exc:
            # Clear partial output from failed image; no partial candidates quietly treated as valid.
            for p in folder.iterdir():
                if p.is_file():p.unlink()
            rr={**base,'status':'error','flags':str(exc)}; (folder/'error.json').write_text(json.dumps(rr,indent=2))
        rows.append(rr);print(key[:8],rr['status'],rr.get('candidate_masks',0),flush=True)
        pd.DataFrame(rows).to_csv(out_dir/'quality_report.csv',index=False)
    report=pd.DataFrame(rows);summary={'version':VERSION,'images_attempted':len(report),'images_completed':int((report.status=='candidate_only_not_training_ready').sum()),'images_failed':int((report.status=='error').sum()),'verified_annotations':0,'training_labels_exported':0,'thresholds':THRESHOLDS,'original_photos_available':original_root is not None}
    for k in ['candidate_masks','lens_pair','temple_masks','centerlines','hinge_endpoint_candidates','rejected_components']:
        summary[k]=int(report[k].fillna(0).sum()) if k in report else 0
    (out_dir/'summary.json').write_text(json.dumps(summary,indent=2)); return report,summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('v1_dir');p.add_argument('out_dir');p.add_argument('--original-root');p.add_argument('--calibration-csv');args=p.parse_args();print(run(args.v1_dir,args.out_dir,args.original_root,args.calibration_csv)[1])
