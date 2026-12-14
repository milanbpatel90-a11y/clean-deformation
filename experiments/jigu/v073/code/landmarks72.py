"""V7.2 candidate landmark geometry. No physical release from uncalibrated masks."""
import numpy as np, cv2
from itertools import permutations
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

def arc_resample(xy,n=65):
    xy=np.asarray(xy,float); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    if len(xy)<2 or s[-1]<=0: raise ValueError('degenerate path')
    return np.stack([np.interp(np.linspace(0,s[-1],n),s,xy[:,k]) for k in range(2)],1),float(s[-1])

def sample(m,p):
    p=np.asarray(p); x=np.floor(p[...,0]).astype(int);y=np.floor(p[...,1]).astype(int)
    if np.any((x<0)|(x>=m.shape[1])|(y<0)|(y>=m.shape[0])):raise ValueError('outside image')
    return m[y,x]

def snap_path(xy,mask,max_distance=2.5):
    """Correct only raster quantization; no bridging, preserve existing pixels."""
    xy=np.asarray(xy,float).copy(); bad=~sample(mask,xy)
    if not bad.any():return xy,0
    d,idx=distance_transform_edt(~mask,return_indices=True)
    x=xy[bad,0].astype(int);y=xy[bad,1].astype(int)
    if (d[y,x]>max_distance).any():return None,0
    xy[bad]=np.stack([idx[1,y,x]+.5,idx[0,y,x]+.5],1)
    # require every sampled segment to remain on the region, not just its vertices
    for a,b in zip(xy[:-1],xy[1:]):
        if not sample(mask,np.linspace(a,b,max(2,int(np.linalg.norm(b-a)*2)+1))).all():return None,0
    return xy,int(bad.sum())

def bend_landmark(xy,mask):
    p,length=arc_resample(xy); sm=gaussian_filter1d(p,1.4,axis=0,mode='nearest')
    u=sm[4:-4]-sm[:-8];v=sm[8:]-sm[4:-4]
    angle=np.arctan2(u[:,0]*v[:,1]-u[:,1]*v[:,0],(u*v).sum(1)); inds=np.arange(4,61)
    # exclude ends, require a sustained turn and avoid selecting an isolated kink.
    eligible=(inds>=int(.42*64))&(inds<=int(.9*64)); score=gaussian_filter1d(np.abs(angle),1.0); score[~eligible]=0
    j=int(score.argmax()); k=inds[j]; near=angle[max(0,j-2):j+3]
    if score[j]<.19 or np.abs(near.sum())<.65*np.abs(near).sum() or not sample(mask,p[k]):return None
    return {'xy':p[k].tolist(),'arc_fraction':float(k/64),'local_turn_deg':float(np.degrees(angle[j])),'status':'projected_bend_candidate'}

def landmark(xy,mask,frames,legs,view,anchor=None,context=None):
    """Orient path from front evidence; actual hinge requires direct frame contact.
    A contact point is a weak candidate and cannot certify a mechanical pivot.
    """
    xy=np.asarray(xy,float); h,w=mask.shape; p,length=arc_resample(xy); fw=max(1,(context or {}).get('span',w))
    dt=(context or {}).get('frame_distance')
    if dt is None:dt=cv2.distanceTransform((~frames).astype('uint8'),cv2.DIST_L2,5) if frames.any() else np.full(mask.shape,np.inf,np.float32)
    ds=sample(dt,p[[0,-1]]);orient=None
    if view=='side' and anchor:
        x=anchor['cut_x_px']; dist=np.abs(p[[0,-1],0]-x)
        if min(dist)<.065*w and abs(dist[0]-dist[1])>.2*w:orient=int(np.argmin(dist))
    elif view=='oblique' and min(ds)<.035*fw and abs(ds[0]-ds[1])>.012*fw:orient=int(np.argmin(ds))
    if orient is None:return {'status':'orientation_unresolved','hinge':None,'ear_tip':None,'bend':None,'physical_length_mm':None,'anatomical_side':None},None
    if orient:xy=xy[::-1].copy();p=p[::-1].copy()
    # Direct contact near proximal point on teacher leg support; do not extend a cut path to a guessed hinge.
    proximal=p[0]; distal=p[-1]; dist=float(sample(dt,proximal)); rad=max(2.,.015*fw)
    yy,xx=np.where(legs & (dt<=max(2.,.0025*fw)))
    if len(xx):
        q=np.stack([xx+.5,yy+.5],1); near=np.linalg.norm(q-proximal,axis=1); q=q[near<=rad]
    else:q=np.empty((0,2))
    hinge=None
    if len(q)>=3 and dist<=rad:
        # local contact cluster must be compact; choose observed pixel nearest proximal endpoint
        if np.ptp(q,axis=0).max()<=2*rad:
            z=q[np.argmin(np.linalg.norm(q-proximal,axis=1))];hinge={'xy':z.tolist(),'distance_to_path_start_px':float(np.linalg.norm(z-proximal)),'status':'teacher_frame_contact_candidate_not_pivot'}
    # Tip cap: find distal boundary in the local continuation direction; never extend outside region.
    v=distal-p[-5]; nv=np.linalg.norm(v);tip=None
    if nv>0:
        v/=nv; dtm=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5); half=max(2,float(sample(dtm,distal))); radius=min(.06*fw,max(4,3.0*half))
        yy,xx=np.where(mask); q=np.stack([xx+.5,yy+.5],1); rel=q-distal; along=rel@v; perp=np.abs(rel[:,0]*v[1]-rel[:,1]*v[0]);keep=(along>=0)&(along<=radius)&(perp<=max(2,half))
        if keep.any():
            q=q[keep]; a=along[keep]; b=perp[keep]; near=a>=a.max()-max(1,half*.2); z=q[near][np.argmin(b[near])]
            # cap touching search limit or image border could be truncated.
            if a.max()<radius-1 and min(z[0],z[1],w-z[0],h-z[1])>max(2,.002*fw) and sample(mask,np.linspace(distal,z,max(2,int(np.linalg.norm(z-distal)*2)+1))).all():
                tip={'xy':z.tolist(),'distance_to_path_end_px':float(np.linalg.norm(z-distal)),'status':'visible_mask_cap_candidate_not_verified_tip'}
    bend=bend_landmark(xy,mask)
    return {'status':'oriented_visible_path_candidate','hinge':hinge,'ear_tip':tip,'bend':bend,'path_start_xy':proximal.tolist(),'path_end_xy':distal.tolist(),'projected_centerline_length_px':length,'physical_length_mm':None,'anatomical_side':None,'complete_physical_temple':False},xy

def descriptor(rgb,mask,xy):
    # Appearance histograms on observed interior along the oriented path; normalized thickness shape.
    p,_=arc_resample(xy,33); lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB); dt=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
    cols=[]; widths=[]
    for x,y in p[4:-4]:
        ix,iy=int(x),int(y); r=max(1,min(8,int(dt[iy,ix]*.5))); crop=lab[max(0,iy-r):iy+r+1,max(0,ix-r):ix+r+1]; m=mask[max(0,iy-r):iy+r+1,max(0,ix-r):ix+r+1];
        if m.any():cols.append(np.median(crop[m],axis=0));widths.append(float(dt[iy,ix]))
    if len(cols)<15:return None
    c=np.asarray(cols); hist=np.concatenate([np.histogram(c[:,i],bins=8,range=(0,256))[0]/len(c) for i in range(3)]); widths=np.array(widths); prof=np.interp(np.linspace(0,1,9),np.linspace(0,1,len(widths)),widths/max(1,np.median(widths)))
    return {'lab_hist':hist.tolist(),'relative_width_profile':prof.tolist()}

def cost(a,b):
    return float(.7*np.abs(np.array(a['lab_hist'])-b['lab_hist']).sum()/6+.3*np.minimum(np.abs(np.array(a['relative_width_profile'])-b['relative_width_profile']),1).mean())

def match_views(a,b):
    """Pair hypotheses only with full competing two-arm assignments. No forced one-arm match."""
    if len(a)!=2 or len(b)!=2:return {'status':'insufficient_two_arm_evidence','matches':[]}
    if any(x.get('descriptor') is None for x in a+b):return {'status':'missing_descriptors','matches':[]}
    C=np.array([[cost(x['descriptor'],y['descriptor']) for y in b] for x in a]); options=sorted((float(np.mean([C[i,j] for i,j in enumerate(p)])),p) for p in permutations(range(2)))
    best,perm=options[0];gap=options[1][0]-best
    result={'cost_matrix':C.tolist(),'assignment_margin':gap,'mean_cost':best,'matches':[]}
    if best>.30 or gap<.075 or any(C[i,j]>.40 for i,j in enumerate(perm)):
        return {**result,'status':'ambiguous_appearance_correspondence'}
    return {**result,'status':'appearance_hypothesis_requires_review','matches':[{'side_region':a[i]['region'],'oblique_region':b[j]['region'],'cost':float(C[i,j]),'anatomical_side':None,'verified':False} for i,j in enumerate(perm)]}

def triangulate(points, cameras, *, correspondence_verified=False, max_reprojection_px=2.,min_ray_angle_deg=3.):
    """Optional calibrated interface: camera K,R,t in a common metric coordinate system (mm).
    User must independently verify correspondence, calibration and scale before calling.
    """
    if correspondence_verified is not True:raise ValueError('independently verified landmark correspondence required')
    if len(points)!=len(cameras) or len(points)<2:raise ValueError('need at least two paired calibrated observations')
    A=[]; Ps=[]; centers=[]
    for xy,c in zip(points,cameras):
        if c.get('calibration_verified') is not True or c.get('units')!='mm' or c.get('undistorted') is not True:raise ValueError('verified metric calibration and undistorted coordinates required')
        K,R,t=np.array(c['K'],float),np.array(c['R'],float),np.array(c['t'],float).reshape(3);xy=np.array(xy,float)
        if K.shape!=(3,3) or R.shape!=(3,3) or xy.shape!=(2,) or not all(np.isfinite(x).all() for x in (K,R,t,xy)) or not np.allclose(R@R.T,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(R),1,atol=1e-5) or K[0,0]<=0 or K[1,1]<=0 or not np.allclose(K[2],[0,0,1]):raise ValueError('invalid camera')
        P=K@np.column_stack([R,t]);Ps.append(P); centers.append(-R.T@t); A.extend([xy[0]*P[2]-P[0],xy[1]*P[2]-P[1]])
    _,s,V=np.linalg.svd(A); X=V[-1];
    if abs(X[3])<1e-10 or s[-2]<1e-9:raise ValueError('degenerate triangulation')
    X=X[:3]/X[3]; rays=[X-c for c in centers]; angles=[np.degrees(np.arccos(np.clip(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1))) for i,a in enumerate(rays) for b in rays[i+1:] if np.linalg.norm(a)*np.linalg.norm(b)>0]
    if not angles or max(angles)<min_ray_angle_deg:raise ValueError('insufficient parallax')
    errors=[]
    for xy,P in zip(points,Ps):
        q=P@np.r_[X,1];
        if q[2]<=0:raise ValueError('negative depth')
        errors.append(float(np.linalg.norm(q[:2]/q[2]-xy)))
    if max(errors)>max_reprojection_px:raise ValueError('reprojection failure')
    return {'xyz_mm':X.tolist(),'reprojection_errors_px':errors,'max_ray_angle_deg':float(max(angles)),'status':'calibrated_candidate_not_production_certification'}
