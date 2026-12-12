"""V7.1 experimental adaptive segmentation and visible-path geometry. No inferred hidden geometry."""
import math
import numpy as np, cv2
from engine import bbox,components,path_geometry,lens_pair,solve,fuse_product

def side_anchor(frames,lenses,legs):
    """Find a tall contiguous front structure at one end of the visible eyewear.
    Teacher masks are fallible; reject two-sided or weak evidence. Work at bounded resolution.
    """
    h,w=legs.shape; allmask=frames|lenses|legs; B=bbox(allmask)
    if B is None:return None
    x0,y0,x1,y1=B; span=x1-x0; height=y1-y0
    if span<.25*w or height<.06*h:return None
    f=min(1,800/w); nw,nh=round(w*f),round(h*f)
    m=cv2.resize((frames|lenses).astype('uint8'),(nw,nh),interpolation=cv2.INTER_NEAREST)>0
    # Long contiguous vertical runs are evidence of the front assembly, not a horizontal arm.
    runs=np.zeros(nw,int); current=np.zeros(nw,int)
    for row in m:
        current=(current+1)*row;runs=np.maximum(runs,current)
    strong=np.flatnonzero(runs>=max(5,.24*height*nh/h)); xs=(strong+.5)*w/nw
    if len(xs)<3:return None
    left=xs[xs<x0+.32*span]; right=xs[xs>x1-.32*span]
    if len(left)/len(xs)>=.85 and len(right)==0: side='image_left';cut=float(left.max()+.008*span)
    elif len(right)/len(xs)>=.85 and len(left)==0:side='image_right';cut=float(right.min()-.008*span)
    else:return None
    if not x0+.035*span<cut<x1-.035*span:return None
    # Distal direction must contain appreciable teacher leg evidence.
    cut=int(round(cut)); keep=np.arange(w)[None,:]>=cut if side=='image_left' else np.arange(w)[None,:]<cut
    if (legs&keep).sum()<.25*max(1,legs.sum()):return None
    return {'front_image_side':side,'cut_x_px':cut,'strong_columns':int(len(xs)),'front_extent_bbox_px':B,'status':'heuristic_front_exclusion_not_hinge'}

def paths(mask,anchor=None,teacher=None):
    """Extract individually supported paths. Reject merged/fragmented components; no gap filling."""
    h,w=mask.shape; working=mask.copy(); flags=[]; out={}; region_masks={}
    if anchor:
        x=anchor['cut_x_px']; left=anchor['front_image_side']=='image_left'
        if left:working[:,:x]=False
        else:working[:,x:]=False
    cs=components(working,max(12,int(h*w*.00015)))
    if anchor:
        long=[c for c in cs if bbox(c)[2]-bbox(c)[0]>=.20*w]
        if len(long)!=len(cs):flags.append('short_fragments_excluded_from_geometry')
        cs=long
    if len(cs)>2:return working,{}, {},['fragmented_geometry_mask']
    # No artificial instance split when touching/occluded; a branched component is rejected by path_geometry.
    for j,c in enumerate(cs,1):
        name=f'temple_region_{j}'; g,why=path_geometry(c)
        if g is None:flags.append(name+':'+why);continue
        if teacher is not None and (c&teacher).sum()/c.sum()<.35:
            flags.append(name+':insufficient_teacher_support');continue
        xy=np.asarray(g['centerline_xy']); end=None
        if anchor:
            x=anchor['cut_x_px']; dist=np.abs(xy[[0,-1],0]-x); j0=int(np.argmin(dist));
            if dist[j0]>.065*w or abs(dist[0]-dist[1])<.20*w:
                flags.append(name+':path_not_linked_to_front_cut');continue
            if j0==1:xy=xy[::-1].copy()
            end=xy[0].tolist()
        # Require meaningful projected extent; prevents small detached accessories becoming arms.
        if np.ptp(xy[:,0])<.20*w and anchor:
            flags.append(name+':short_distal_fragment');continue
        dt=cv2.distanceTransform(c.astype('uint8'),cv2.DIST_L2,5)
        inds=np.unique(np.round(np.linspace(0,len(xy)-1,25)).astype(int)); q=xy[inds]; xx=np.clip(q[:,0].astype(int),0,w-1); yy=np.clip(q[:,1].astype(int),0,h-1)
        allx=np.clip(xy[:,0].astype(int),0,w-1); ally=np.clip(xy[:,1].astype(int),0,h-1)
        if not c[ally,allx].all():flags.append(name+':path_sampling_outside_mask');continue
        widths=(2*dt[yy,xx]).tolist()
        g.update(centerline_xy=xy.tolist(),endpoints_xy=[xy[0].tolist(),xy[-1].tolist()],bbox_px=bbox(c),width_profile_px=[{'xy':p.tolist(),'width_px':float(v)} for p,v in zip(q,widths)],front_cut_endpoint_xy=end,hinge_endpoint_candidate_xy=None,ear_tip_candidate_xy=xy[-1].tolist() if anchor else None,anatomical_side=None,physical_length_mm=None,path_scope='visible_partial_after_front_cut' if anchor else 'visible_component_unverified_endpoints',teacher_overlap=float((c&teacher).sum()/c.sum()) if teacher is not None else None)
        # Bend is only a curvature maximum after arclength resampling, not a physical landmark.
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]; bend=None
        if len(xy)>12 and arc[-1]>0:
            t=np.linspace(0,arc[-1],33);p=np.stack([np.interp(t,arc,xy[:,k]) for k in range(2)],1);a=p[2:-2]-p[:-4];b=p[4:]-p[2:-2];ang=np.arctan2(np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]),(a*b).sum(1)); idx=int(np.argmax(ang[3:-3])+3) if len(ang)>6 else int(np.argmax(ang));
            if ang[idx]>.25:bend=p[idx+2].tolist()
        g['bend_candidate_xy']=bend;out[name]=g;region_masks[name]=c
    return working,out,region_masks,flags

def infer(rgb,ri,frames,lenses,legs,student,v7mask=None):
    view=ri['view']; flags=[]; shape=rgb.shape[:2]
    for m in (frames,lenses,legs,student):
        if m.shape!=shape or m.dtype!=bool:raise ValueError('bad mask shape/type')
    anchor=side_anchor(frames,lenses,legs)
    # Geometry can challenge classifier confidence, but does not silently relabel the camera pose.
    if view in ('front','folded','unknown'):
        masks,geo,flags=solve(rgb,ri,frames,lenses,legs)
        if anchor:flags.append('side_like_geometry_conflicts_with_route_review')
        return masks,geo,flags,{'selected_source':None,'side_anchor':anchor,'route_verified':False}
    if view=='side':
        base=student.copy(); source='v63_refined_side'
        if not base.any() or (base&legs).sum()/max(1,base.sum())<.20:
            return {},{},['side_student_teacher_disagreement'],{'selected_source':None,'side_anchor':anchor,'route_verified':False}
    elif view=='oblique':
        if v7mask is None or not v7mask.any():return {},{},['oblique_v7_candidate_missing'],{'selected_source':None,'side_anchor':anchor,'route_verified':False}
        base=v7mask.copy();source='v7_oblique'
    else:raise ValueError(view)
    masks={'temple_visible_union':base};geo={}
    if view=='side' and anchor is None:
        flags.append('side_front_anchor_unresolved_no_geometry')
    else:
        working,geo,regions,why=paths(base,anchor if view=='side' else None,legs)
        geometry_source='selected_segmentation'
        if view=='side':
            # Geometry-only fallback uses original teacher pixels, with student agreement checked per arm.
            tw,tg,tr,tf=paths(legs,anchor,student)
            if len(tg)>len(geo):
                working,geo,regions,why=tw,tg,tr,tf;geometry_source='teacher_geometry_fallback'
        masks['geometry_support_only']=working;masks.update(regions);flags.extend(why)
        for g in geo.values():g['geometry_source']=geometry_source
    if len(geo)!=2:flags.append('two_individual_arms_not_established')
    flags.extend(['projected_visible_geometry_only','anatomical_side_unresolved','physical_scale_pose_unverified'])
    return masks,geo,flags,{'selected_source':source,'side_anchor':anchor,'route_verified':False,'geometry_arm_count':len(geo)}

def product(items):
    p=fuse_product(items);p['landmark_correspondence']={'status':'not_established','matches':[]};p['calibration']={'status':'blocked_missing_verified_camera_pose_and_scale','physical_mm':None};p['production_ready']=False;p['glb_export_allowed']=False
    side=[r for r in items if r['route']['view']=='side'];p['side_two_path_candidates']=any(sum(k.startswith('temple_region_') for k in r['geometry'])==2 for r in side)
    if not p['side_two_path_candidates']:p['flags'].append('two_side_paths_not_established')
    if any('side_like_geometry_conflicts_with_route_review' in r['flags'] for r in items):p['flags'].append('view_conflict_review')
    p['status']='request_review_or_additional_views' if p['flags'] else 'candidate_2d_evidence_only';return p
