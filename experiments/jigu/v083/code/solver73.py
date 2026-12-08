"""Experimental normalized scaffold fitting. No metric or anatomical release from weak evidence."""
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist
from itertools import permutations

def resample(p,n=40,closed=False):
    p=np.asarray(p,float)
    if closed:p=np.vstack([p,p[0]])
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    if len(p)<2 or s[-1]<1e-8:raise ValueError('degenerate contour')
    return np.column_stack([np.interp(np.linspace(0,s[-1],n,endpoint=not closed),s,p[:,j]) for j in range(p.shape[1])])

def lens_pair(mask):
    h,w=mask.shape;n,lab,stats,_=cv2.connectedComponentsWithStats((mask>0).astype('uint8'))
    ids=sorted(range(1,n),key=lambda i:stats[i,4],reverse=True)[:2]
    if len(ids)!=2:return None
    a,b=stats[ids];
    if min(a[4],b[4])<.008*h*w or min(a[4],b[4])/max(a[4],b[4])<.35:return None
    ids.sort(key=lambda i:stats[i,0]);a,b=stats[ids]
    if a[0]+a[2]>b[0]+.08*w or min(a[0],b[0])<=0 or max(a[0]+a[2],b[0]+b[2])>=w:return None
    out=[]
    for i in ids:
        cs,_=cv2.findContours((lab==i).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        out.append(resample(max(cs,key=cv2.contourArea)[:,0,:],48,True))
    return np.array(out)

def scaffold(pair):
    p=np.asarray(pair,float); lo=p.reshape(-1,2).min(0);hi=p.reshape(-1,2).max(0);span=hi[0]-lo[0]
    if span<=0:raise ValueError('invalid front span')
    c=(lo+hi)/2; p=(p-c)/span
    lens=np.concatenate([p,np.zeros((*p.shape[:2],1))],axis=-1)
    # Nominal outer-upper attachment: geometry prior, not measured pivot.
    anchors=[]
    for j,k in enumerate([-1,1]):
        q=p[j]; outer=q[np.argsort(k*q[:,0])[-max(4,len(q)//5):]]; target=q[:,1].min()+.26*np.ptp(q[:,1]); z=outer[np.argmin(abs(outer[:,1]-target))];anchors.append([float(z[0]+k*.025),float(z[1]),0.])
    return {'lens_xyz':lens,'anchors':np.array(anchors),'front_origin_px':c,'front_span_px':float(span),'units':'normalized_front_lens_span','asset_type':'image_derived_planar_scaffold_not_production_mesh'}

def project(xyz,pose):
    # pitch,yaw,roll radians; scale and translation in normalized image coordinates
    p=np.asarray(pose,float);R=Rotation.from_euler('xyz',p[:3]).as_matrix();return np.asarray(xyz)@R[:2].T*np.exp(p[3])+p[4:6]

def chamfer(a,b):
    d=cdist(a,b);return np.r_[d.min(1),d.min(0)]

def lens_residual(sc,obs,pose):
    pred=project(sc['lens_xyz'],pose);return np.concatenate([chamfer(pred[i],obs[i]) for i in range(2)])

def pose_hypotheses(sc,obs):
    """Planar evidence cannot distinguish sign/depth; retain both hypotheses."""
    obs=np.asarray(obs,float); cen=obs.reshape(-1,2).mean(0); span=np.ptp(obs.reshape(-1,2)[:,0]);out=[]
    for sign in (-1,1):
        x=[0,sign*.55,0,np.log(max(.15,span)),*cen]; lo=[-.65,-1.35 if sign<0 else .02,-.65,-3,-2,-2];hi=[.65,-.02 if sign<0 else 1.35,.65,2,2,2]
        opt=least_squares(lambda p:lens_residual(sc,obs,p),x,bounds=(lo,hi),loss='soft_l1',f_scale=.015,max_nfev=180,ftol=1e-5)
        r=lens_residual(sc,obs,opt.x);out.append({'pose':opt.x,'contour_rmse':float(np.sqrt(np.mean(r*r))),'yaw_sign':sign,'converged':bool(opt.success)})
    return out

def temples(sc,shape,n=48):
    """Shared symmetric 3D prior: length, downward bend, splay and bend start."""
    length,drop,splay,bend=shape;t=np.linspace(0,1,n); tail=np.maximum(0,(t-bend)/(1-bend));out=[]
    for k,a in zip([-1,1],sc['anchors']):out.append(a+np.column_stack([k*splay*t,drop*tail**2,length*t]))
    return np.array(out)

def path_residual(pred,paths,perm):
    out=[]
    for k,j in enumerate(perm):
        p=paths[j];d=cdist(p,pred[k]);out.extend(d.min(1));
        # distal endpoint is only a candidate; weakly constrain it, never force proximal cut to hinge
        out.extend(.45*(p[-1]-pred[k,-1]))
    return np.asarray(out)

def joint_fit(sc,obs,oh,op,sp,max_nfev=160):
    """All competing assignments and side yaw signs; shared shape, fixed oblique lens pose.
    Side camera is inferred from partial paths, so cannot be certified.
    """
    opts=[]
    for h in oh:
        if h['contour_rmse']>.07:continue
        for a in permutations(range(2)):
            for b in permutations(range(2)):
                for sign in [-1,1]:
                    scale=max(.2,np.mean([np.linalg.norm(p[-1]-p[0]) for p in sp]));cen=np.concatenate(sp).mean(0)
                    side0=np.array([0.,sign*1.35,0.,np.log(scale),0.,0.]);side0[4:]=cen-project(temples(sc,[1.,.18,.025,.72]),side0).reshape(-1,2).mean(0)
                    x=np.r_[1.,.18,.025,.72,side0];lo=np.array([.55,.015,-.12,.45,-.65,-1.65 if sign<0 else .95,-.65,-3,-2,-2]);hi=np.array([1.7,.55,.18,.9,.65,-.95 if sign<0 else 1.65,.65,2,2,2]);x=np.clip(x,lo+1e-6,hi-1e-6)
                    def fun(z):
                        q=temples(sc,z[:4]);r1=path_residual(project(q,h['pose']),op,a);r2=path_residual(project(q,z[4:]),sp,b);return np.r_[r1,r2,.035*(z[:4]-[1,.18,.025,.72])]
                    fit=least_squares(fun,x,bounds=(lo,hi),loss='soft_l1',f_scale=.02,max_nfev=max_nfev,ftol=1e-5);q=temples(sc,fit.x[:4]);r1=path_residual(project(q,h['pose']),op,a);r2=path_residual(project(q,fit.x[4:]),sp,b);score=float(np.sqrt(np.mean(np.r_[r1,r2]**2)))
                    opts.append({'score':score,'oblique_rmse':float(np.sqrt(np.mean(r1*r1))),'side_rmse':float(np.sqrt(np.mean(r2*r2))),'shape':fit.x[:4].tolist(),'side_pose':fit.x[4:].tolist(),'oblique_pose':h['pose'].tolist(),'oblique_assignment':list(a),'side_assignment':list(b),'side_yaw_sign':sign,'oblique_yaw_sign':h['yaw_sign'],'converged':bool(fit.success)})
    return sorted(opts,key=lambda o:o['score'])

def decision(options):
    if not options:return {'status':'no_fit','verified':False}
    best=options[0]; relation=lambda o:tuple(o['side_assignment'][o['oblique_assignment'].index(j)] for j in range(2))
    # Compare against distinct cross-view correspondence, not simply alternate continuous solutions.
    rival=next((o for o in options[1:] if relation(o)!=relation(best)),None)
    gap=None if rival is None else rival['score']-best['score']; status='hypothesis_only'
    if not best['converged']:status='optimizer_not_converged'
    elif best['score']>.035:status='poor_fit'
    elif gap is None or gap<.012:status='ambiguous_correspondence'
    else:status='candidate_requires_independent_verification'
    return {'status':status,'verified':False,'alternative_assignment_gap':gap,'best':best,'hypotheses':len(options),'anatomical_identity':None,'physical_mm':None,'glb_export_allowed':False}

def calibrated_pose(xyz,xy,K,*,verified=False,units=None,max_rmse_px=2.):
    """Independent 3D-to-2D landmark interface; no inference from catalog labels."""
    x=np.asarray(xyz,float);y=np.asarray(xy,float);K=np.asarray(K,float)
    if verified is not True or units!='mm':raise ValueError('verified metric template landmarks and undistorted correspondences required')
    if x.ndim!=2 or x.shape[1]!=3 or y.shape!=(len(x),2) or len(x)<6 or np.linalg.matrix_rank(x-x.mean(0))<3 or K.shape!=(3,3) or not all(np.isfinite(a).all() for a in [x,y,K]) or min(K[0,0],K[1,1])<=0 or not np.allclose(K[2],[0,0,1]):raise ValueError('invalid or planar input')
    ok,r,t=cv2.solvePnP(x,y,K,None,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:raise ValueError('pose failed')
    R=cv2.Rodrigues(r)[0];q,_=cv2.projectPoints(x,r,t,K,None);err=float(np.sqrt(np.mean(np.sum((q[:,0]-y)**2,axis=1))))
    if np.min((x@R.T+t.ravel())[:,2])<=0 or err>max_rmse_px:raise ValueError('pose validation failed')
    return {'R':R.tolist(),'t_mm':t.ravel().tolist(),'reprojection_rmse_px':err,'status':'calibrated_pose_candidate_not_production_certified'}

def anatomical_hypothesis(template,observed,camera,K,*,registry_verified=False,pose_verified=False,max_error_px=5.,min_margin_px=4.):
    """Optional externally verified metric registry and pose, not used on the pilot.
    template: {'wearer_left': [[hinge xyz],[tip xyz]], 'wearer_right': ...};
    observed: two image-space [hinge,tip] pairs, undistorted and independently reviewed.
    Returns a proposed identity only; no certified deformation inputs.
    """
    if registry_verified is not True or pose_verified is not True:raise ValueError('verified anatomical registry and pose required')
    names=['wearer_left','wearer_right'];x=np.array([template[k] for k in names],float);y=np.array(observed,float);R=np.array(camera['R'],float);t=np.array(camera['t_mm'],float);K=np.array(K,float)
    if x.shape!=(2,2,3) or y.shape!=(2,2,2) or R.shape!=(3,3) or t.shape!=(3,) or K.shape!=(3,3) or not all(np.isfinite(v).all() for v in [x,y,R,t,K]) or not np.allclose(R@R.T,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(R),1,atol=1e-5) or min(K[0,0],K[1,1])<=0 or not np.allclose(K[2],[0,0,1]):raise ValueError('invalid registry or camera')
    q=x@R.T+t
    if np.min(q[...,2])<=0:raise ValueError('negative depth')
    q=q@K.T;q=q[...,:2]/q[...,2:3];opts=[]
    for a in permutations(range(2)):
        e=np.linalg.norm(q-y[list(a)],axis=-1);opts.append((float(np.sqrt(np.mean(e**2))),float(e.max()),a))
    opts.sort();best,rival=opts;good=best[1]<=max_error_px and rival[0]-best[0]>=min_margin_px
    return {'status':'anatomical_hypothesis_requires_review' if good else 'ambiguous_or_poor_fit','assignment':{k:int(i) for k,i in zip(names,best[2])} if good else None,'rmse_px':best[0],'assignment_margin_px':rival[0]-best[0],'verified':False,'glb_export_allowed':False}
