"""Jigu V7 experimental catalog-view routing and 2D geometry. Never certifies a GLB."""
from pathlib import Path
import hashlib, json, math, csv
import cv2, numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize
VIEWS=('front','oblique','side','folded')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))
def read(p): return list(csv.DictReader(open(p,newline='')))
def features(rgb):
    g=cv2.cvtColor(cv2.resize(rgb,(160,80),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY)
    hog=cv2.HOGDescriptor((160,80),(16,16),(8,8),(8,8),9)
    # HOG plus normalized coarse luminance; same preprocessing at train and inference.
    v=hog.compute(g).ravel(); small=cv2.resize(g,(20,10)).ravel()/255.
    return np.concatenate([v,small]).astype('float32')
def domain(rgb):
    h,w=rgb.shape[:2]; k=max(1,round(min(h,w)*.04)); border=np.concatenate([rgb[:k].reshape(-1,3),rgb[-k:].reshape(-1,3),rgb[:, :k].reshape(-1,3),rgb[:,-k:].reshape(-1,3)])
    b=border.astype('float32'); neutral=(b.min(1)>195)&(np.ptp(b,axis=1)<25)
    return bool(1.65<=w/h<=2.4 and neutral.mean()>.95 and np.percentile(np.abs(b-np.median(b,axis=0)),95)<25)
def route(rgb, weights, override=None):
    if override is not None:
        if override not in VIEWS: raise ValueError('invalid view override')
        return dict(view=override,source='user_declared_not_pose_verified',confidence=None,margin=None,catalog_like=domain(rgb))
    x=(features(rgb)-weights['mean'])/weights['scale']; z=weights['coef']@x+weights['intercept']; p=np.exp(z-z.max());p/=p.sum(); idx=np.argsort(p); conf=float(p[idx[-1]]);margin=float(p[idx[-1]]-p[idx[-2]]); d=domain(rgb)
    return dict(view=VIEWS[idx[-1]] if d and conf>=.75 and margin>=.25 else 'unknown',source='catalog_classifier_unverified_pose',confidence=conf,margin=margin,catalog_like=d,probabilities={k:float(v) for k,v in zip(VIEWS,p)})
def dil(m,r):return cv2.dilate(m.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0
def ero(m,r):return cv2.erode(m.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0
def components(m,min_area=1):
    n,lab,st,_=cv2.connectedComponentsWithStats(m.astype('uint8'),8)
    return [lab==i for i in sorted(range(1,n),key=lambda i:st[i,4],reverse=True) if st[i,4]>=min_area][:12]
def bbox(m):
    y,x=np.where(m); return [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)] if len(x) else None
def lens_pair(m):
    h,w=m.shape; c=components(m,max(20,int(.008*h*w)))
    if len(c)!=2:return None
    a,b=sorted(c,key=lambda q:bbox(q)[0]); A,B=bbox(a),bbox(b);gap=B[0]-A[2]; ca=(A[1]+A[3])/2;cb=(B[1]+B[3])/2
    if not (.45<=a.sum()/b.sum()<=2.2 and 0<=gap<=.35*w and abs(ca-cb)<.12*h and all(.4<=(s[2]-s[0])/max(1,s[3]-s[1])<=3.5 for s in [A,B])):return None
    return a,b
def path_geometry(m):
    # Work at bounded resolution; return projected coordinates, not metric measurements.
    h,w=m.shape; f=min(1.,800/max(h,w)); nw,nh=max(1,round(w*f)),max(1,round(h*f)); small=cv2.resize(m.astype('uint8'),(nw,nh),interpolation=cv2.INTER_NEAREST)>0
    sk=skeletonize(small); pts=np.argwhere(sk); n=len(pts)
    if n<6 or n>10000:return None,'insufficient_or_complex_skeleton'
    lookup={tuple(p):i for i,p in enumerate(pts)}; ii=[];jj=[];vv=[]
    for i,(y,x) in enumerate(pts):
        for dy,dx in [(0,1),(1,-1),(1,0),(1,1)]:
            j=lookup.get((y+dy,x+dx))
            if j is not None:
                # Suppress diagonal shortcut across an orthogonal neighbor.
                if dx and dy and ((y+dy,x) in lookup or (y,x+dx) in lookup):continue
                wt=math.hypot(dx*w/nw,dy*h/nh);ii.extend([i,j]);jj.extend([j,i]);vv.extend([wt,wt])
    g=coo_matrix((vv,(ii,jj)),shape=(n,n)).tocsr();degree=np.diff(g.indptr); ends=np.where(degree==1)[0]
    if len(ends)<2 or len(ends)>16 or (degree==0).any() or g.nnz//2!=n-1:return None,'branched_cyclic_or_disconnected_skeleton'
    # A tree may have short medial-axis spurs. Keep only its longest endpoint path,
    # and abstain if discarded branches are substantial (possible merged temples).
    dd,prev=dijkstra(g,indices=ends,return_predecessors=True);de=dd[:,ends]
    if not np.isfinite(dd).all():return None,'disconnected_skeleton'
    a,b=np.unravel_index(np.argmax(de),de.shape);j=int(ends[b]);length=float(de[a,b]);path=[j]
    while j!=ends[a] and len(path)<=n:
        j=int(prev[a,j]);path.append(j)
    off=np.ones(n,bool);off[path]=False
    dt=cv2.distanceTransform(small.astype('uint8'),cv2.DIST_L2,5);width=float(np.median([2*dt[tuple(pts[i])]/f for i in path]));spur=0.
    if off.any():
        spur=float(dijkstra(g,indices=np.array(path),min_only=True)[off].max())
        if off.mean()>.15 or spur>2*width:return None,'substantial_branch_possible_merged_arms'
    xy=[[round((float(pts[i,1])+.5)*w/nw,2),round((float(pts[i,0])+.5)*h/nh,2)] for i in path]
    dt=cv2.distanceTransform(small.astype('uint8'),cv2.DIST_L2,5);width=float(np.median([2*dt[tuple(pts[i])]/f for i in path]));
    if length<4*width:return None,'not_elongated'
    return dict(projected_centerline_length_px=length,median_projected_thickness_px=width,centerline_xy=xy,endpoints_xy=[xy[0],xy[-1]],physical_length_mm=None,discarded_skeleton_fraction=float(off.mean()),max_discarded_spur_px=spur),None

def solve(rgb, route_info, frames, lenses, legs, prob=None):
    h,w=rgb.shape[:2];shape=(h,w);view=route_info['view']; masks={};flags=[];geo={};rad=max(1,round(max(shape)*.002));
    for a in [frames,lenses,legs]:
        if a.shape!=shape or a.dtype!=bool:raise ValueError('invalid teacher mask')
    if view=='unknown':return masks,geo,['view_unknown_request_explicit_view']
    if view in ('front','folded'):
        # Folded images are explicitly not used for dimensional extraction.
        if view=='folded':return masks,geo,['folded_diagnostic_only']
        if frames.any():masks['frame_candidate']=frames.copy()
        pair=lens_pair(lenses)
        if pair is None:flags.append('unresolved_lens_pair');return masks,geo,flags
        a,b=pair;masks.update(lens_image_left=a,lens_image_right=b);A,B=bbox(a),bbox(b)
        geo['front_projected']={'lens_image_left_wh_px':[A[2]-A[0],A[3]-A[1]],'lens_image_right_wh_px':[B[2]-B[0],B[3]-B[1]],'interlens_gap_px':B[0]-A[2],'frame_bbox_px':bbox(frames),'physical_mm':None}
        # Rims are observed frame pixels close to the lens boundary, never filled synthetic rings.
        band=max(rad,round(w*.015));safe=frames&~(a|b)&~dil(legs,rad)
        for name,m in [('rim_image_left',a),('rim_image_right',b)]:
            v=safe&dil(m,band)
            if v.any():masks[name]=v
        bridge=np.zeros(shape,bool); y0=max(A[1],B[1]);y1=min(A[3],B[3]);bridge[y0:y0+max(0,(y1-y0)//2),A[2]:B[0]]=True;bridge &= safe
        if bridge.any():masks['bridge_candidate']=bridge
        flags+=['front_only_temple_measurement_not_supported','image_side_not_anatomical','front_components_teacher_only'];return masks,geo,flags
    if prob is None or prob.shape!=shape or not np.isfinite(prob).all() or prob.min()<0 or prob.max()>1:return masks,geo,['missing_valid_v63_prediction']
    if not legs.any():return masks,geo,['no_teacher_temple']
    # Anchor to actual teacher support. Do not use a filled bbox/hull or infer occluded areas.
    # No blanket lens subtraction: arms may be visible through lenses, and teachers can overlap.
    support=prob>=.5; agreement=legs&support
    if (agreement.sum()/max(1,legs.sum()))<.20:return masks,geo,['teacher_student_disagreement']
    candidates=[]
    for c in components(legs,max(12,int(h*w*.00015))):
        if (c&support).sum()/c.sum()<.20:continue
        # Keep actual teacher boundary, not student-only expanded foreground.
        candidates.append(c)
    if not candidates:return masks,geo,['no_supported_temple_component']
    combined=np.logical_or.reduce(candidates);masks['temple_visible_union']=combined
    if len(candidates)>2:flags.append('fragmented_teacher_no_instance_assignment');return masks,geo,flags
    for i,c in enumerate(candidates):
        name=f'temple_region_{i+1}';masks[name]=c;g,reason=path_geometry(c)
        if g is None:flags.append(f'{name}:{reason}');continue
        g['bbox_px']=bbox(c);g['teacher_student_overlap_fraction']=float((c&support).sum()/c.sum());g['anatomical_side']=None
        # Endpoint proximity is a hypothesis, not verified hinge placement.
        if frames.any():
            dt=cv2.distanceTransform((~frames).astype('uint8'),cv2.DIST_L2,5); ds=[float(dt[min(h-1,int(y)),min(w-1,int(x))]) for x,y in g['endpoints_xy']];j=int(np.argmin(ds));g['hinge_endpoint_candidate_xy']=g['endpoints_xy'][j] if ds[j]<.035*w and abs(ds[0]-ds[1])>.01*w else None
        geo[name]=g
    flags+=['projected_geometry_only','teacher_student_not_independent','anatomical_side_unresolved'];return masks,geo,flags

def fuse_product(items):
    views={r['route']['view'] for r in items}; flags=[]
    if len({r['image_sha256'] for r in items})!=len(items):flags.append('duplicate_image')
    for v in ['front','oblique','side']:
        if v not in views:flags.append('missing_'+v)
    if not any(r['geometry'].get('front_projected') for r in items):flags.append('missing_front_geometry')
    if not any(r['route']['view']=='side' and any(k.startswith('temple_region_') for k in r['geometry']) for r in items):flags.append('missing_side_centerline')
    return {'view_coverage':sorted(views),'flags':flags,'status':'candidate_2d_evidence_only' if not flags else 'request_review_or_additional_views','physical_mm':None,'production_ready':False,'glb_export_allowed':False,'reason':'No verified camera pose, scale, anatomical correspondence or physical validation.'}
