import numpy as np,cv2,pytest
from solver73 import *

def example():
    t=np.linspace(0,2*np.pi,48,endpoint=False);p=np.array([np.column_stack([x+.18*np.cos(t),.16*np.sin(t)]) for x in [-.29,.29]])
    return scaffold(p)

def test_pair():
    m=np.zeros((300,600),np.uint8);cv2.ellipse(m,(160,150),(95,70),0,0,360,255,-1);cv2.ellipse(m,(440,150),(95,70),0,0,360,255,-1);assert lens_pair(m).shape==(2,48,2);assert lens_pair(np.zeros_like(m)) is None

def test_clipped():
    m=np.zeros((300,600),np.uint8);cv2.circle(m,(30,150),80,255,-1);cv2.circle(m,(440,150),80,255,-1);assert lens_pair(m) is None

def test_normalization():
    s=example();assert np.isclose(np.ptp(s['lens_xyz'][...,0]),1);assert np.all(s['lens_xyz'][...,2]==0);assert s['anchors'][0,0]<s['anchors'][1,0]

def test_projection_and_planar_ambiguity():
    s=example();p=np.array([.11,.6,.03,np.log(.72),.48,.25]);o=project(s['lens_xyz'],p);q=pose_hypotheses(s,o);assert len(q)==2;assert max(a['contour_rmse'] for a in q)<.008

def test_shape():
    s=example();q=temples(s,[1,.2,.04,.7]);assert np.allclose(q[:,0],s['anchors']);assert np.allclose(q[:,-1,2],1);assert np.allclose(q[:,-1,1]-q[:,0,1],.2)

def test_partial():
    s=example();q=temples(s,[1,.2,.04,.7]);p=project(q,[0,1.2,0,0,0,0]);assert np.max(abs(path_residual(p,[p[0,20:],p[1,20:]],(0,1))))<1e-7

def test_assignment_gate():
    a={'score':.01,'converged':True,'side_assignment':[0,1],'oblique_assignment':[0,1]};b={**a,'score':.011,'side_assignment':[1,0]};assert decision([a,b])['status']=='ambiguous_correspondence';assert decision([a,b])['verified'] is False

def test_good_fit_not_release():
    a={'score':.01,'converged':True,'side_assignment':[0,1],'oblique_assignment':[0,1]};b={**a,'score':.05,'side_assignment':[1,0]};d=decision([a,b]);assert d['status']=='candidate_requires_independent_verification' and not d['glb_export_allowed'] and d['physical_mm'] is None

def test_pose_metric():
    x=np.array([[a,b,c] for a in [-30,30] for b in [-20,20] for c in [0,50]],float);K=np.array([[950.,0,640],[0,950,360],[0,0,1]]);r=np.array([.1,.3,-.04]);t=np.array([10.,-5.,600.]);y,_=cv2.projectPoints(x,r,t,K,None);p=calibrated_pose(x,y[:,0],K,verified=True,units='mm');assert np.linalg.norm(np.array(p['t_mm'])-t)<1e-5;assert np.max(abs(np.array(p['R'])-cv2.Rodrigues(r)[0]))<1e-6

def test_pose_gates():
    x=np.zeros((8,3));y=np.zeros((8,2));K=np.eye(3)
    with pytest.raises(ValueError):calibrated_pose(x,y,K)
    with pytest.raises(ValueError):calibrated_pose(x,y,K,verified=True,units='mm')

def test_joint_synthetic():
    s=example();o=np.array([.05,.6,.02,np.log(.65),.42,.18]);p=np.array([.1,1.4,.02,np.log(.55),.4,.2]);shape=[1.,.18,.025,.72];q=temples(s,shape);op=project(q,o);sp=project(q,p);obs=project(s['lens_xyz'],o);h=[{'pose':o,'yaw_sign':1,'contour_rmse':0.}];opts=joint_fit(s,obs,h,[op[0],op[1]],[sp[1],sp[0]],max_nfev=70);assert len(opts)==8;assert opts[0]['score']<.006;assert decision(opts)['verified'] is False

def test_anatomical_registry():
    tpl={'wearer_left':[[-30,0,0],[-30,5,100]],'wearer_right':[[30,0,0],[30,5,100]]};K=np.array([[900.,0,640],[0,900,360],[0,0,1]]);cam={'R':np.eye(3).tolist(),'t_mm':[0,0,500]};p=np.array(list(tpl.values()))+cam['t_mm'];p=p@K.T;p=p[...,:2]/p[...,2:3];d=anatomical_hypothesis(tpl,p[::-1],cam,K,registry_verified=True,pose_verified=True);assert d['assignment']=={'wearer_left':1,'wearer_right':0} and not d['verified'];
    with pytest.raises(ValueError):anatomical_hypothesis(tpl,p,cam,K)
    d=anatomical_hypothesis(tpl,np.stack([p.mean(0)]*2),cam,K,registry_verified=True,pose_verified=True);assert d['assignment'] is None
