import os,pytest,numpy as np
from pathlib import Path
from contour75 import *
from validate75 import screen,triangle_overlap
ROOT=Path(os.environ.get('V75_ROOT',Path(__file__).resolve().parents[1]))
@pytest.fixture
def a():return Asset(ROOT/'templates/panto_acetate.glb')
def synthetic_obs(a):
 p=np.array([resample(x,96,True) for x in source_polys(a)]);p[:,:,1]*=-1;return p

def test_all_assets():
 files=list((ROOT/'templates').glob('*.glb'));assert len(files)==11
 for f in files:
  a=Asset(f);assert a.registry()['overlap']['exact_alias'];assert a.registry()['anatomical_identity_verified'] is False

def test_radial():
 p=np.array([[-1.,-1.],[1,-1],[1,1],[-1,1]]);r=radial(p,np.zeros(2));assert r.min()==pytest.approx(1);assert r.max()==pytest.approx(np.sqrt(2))

def test_outside_rejected():
 with pytest.raises(ValueError):radial(np.array([[-1.,-1.],[1,-1],[1,1],[-1,1]]),np.array([5.,0.]))

def test_matching(a):
 assert ranking(a,synthetic_obs(a))<.003

def test_deform(a):
 obs=synthetic_obs(a);obs[:,:,1]*=1.1;w=Warp(a,obs);q,h=w.apply();before=ious(a,{n:v for n,(v,f,p) in a.mesh.items()},w.target);after=ious(a,q,w.target);assert np.mean(after)>np.mean(before);assert min(after)>.97;assert checks(a,q)['pass_local_checks'];assert checks(a,q)['production_ready'] is False;assert a.overlap()['exact_alias']
 for n,v in h.items():assert np.allclose(v[:2],w.xy(a.helper[n][None,:2])[0])

def test_bounds(a):
 obs=synthetic_obs(a);obs[:,:,1]*=3
 with pytest.raises(ValueError):Warp(a,obs)

def test_calibration(a):
 q={n:v.copy() for n,(v,f,p) in a.mesh.items()};d=dimensions(a,q);s,r=calibrate(a,q,{'verified':True,'units':'mm','evidence_id':'synthetic','front_width':d['front_width']*1.05,'independent_dimensions':{'lens_width_image_left':d['lens_width_image_left']*1.05}});assert r['scale']==pytest.approx(1.05);assert r['independent_checks']['lens_width_image_left']['absolute_error_mm']<1e-4;assert r['production_ready'] is False

def test_calibration_reject(a):
 q={n:v.copy() for n,(v,f,p) in a.mesh.items()}
 with pytest.raises(ValueError):calibrate(a,q,{'verified':False,'units':'mm','front_width':140})
 with pytest.raises(ValueError):calibrate(a,q,{'verified':True,'units':'mm','evidence_id':'x','front_width':140,'independent_dimensions':{'front_width':140}})

def test_intersections():
 t=np.array([[0.,0,0],[2,0,0],[0,2,0]]);u=np.array([[.5,.5,-1],[.5,.5,1],[1,.5,0]]);assert triangle_overlap(t,u);assert not triangle_overlap(t,u+10);assert triangle_overlap(t,t+.1*np.array([1,1,0]));assert not triangle_overlap(t,t+np.array([3,0,0]));assert screen(np.vstack([t,u]),np.array([[0,1,2],[3,4,5]]))['nonadjacent_intersect_or_touch_pairs']==1
