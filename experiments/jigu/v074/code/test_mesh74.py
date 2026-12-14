import os,json,hashlib,struct
from pathlib import Path
import numpy as np,pytest,trimesh
from mesh74 import Asset, normalized,curves,decision
ROOT=Path(os.environ.get('V74_ROOT','/tmp/v74/input'))
@pytest.fixture
def asset():return Asset(ROOT/'browline_acetate.glb')
def test_registry(asset):
 r=asset.registry();assert len(r['parts'])==10 and r['overlap']['exact_alias'] and r['overlap']['exact_duplicate_triangles']==2264 and not r['anatomical_identity_verified']
def test_native_identity(asset):
 q=asset.deform([1,1,1,0,0,0,0]);assert all(np.allclose(q[n],v) for n,(v,_,_) in asset.mesh.items())
def test_independent_arms(asset):
 q=asset.deform([1,1.1,1,0,0,0,0]);assert np.ptp(q['LeftTemple'][:,2])>np.ptp(asset.mesh['LeftTemple'][0][:,2]);assert np.allclose(q['RightTemple'],asset.mesh['RightTemple'][0]);assert np.allclose(q['LeftHinge'],asset.mesh['LeftHinge'][0])
def test_root_preserved(asset):
 v=asset.mesh['LeftTemple'][0];p=asset.registry()['sides']['Left']['pivot'];t=np.clip((p[2]-v[:,2])/max(1,p[2]-v[:,2].min()),0,1);q=asset.deform([1,1.15,.9,.03,.04,.02,.01]);assert np.allclose(q['LeftTemple'][t<=.06],v[t<=.06])
def test_bounds(asset):
 with pytest.raises(AssertionError):asset.deform([1,3,1,0,0,0,0])
def test_mesh_curve(asset):
 q=normalized(asset,asset.deform([1,1,1,0,0,0,0]));c=curves(asset,q);assert c.shape==(2,32,3) and np.isfinite(c).all() and np.all(c[:,-1,2]>c[:,0,2])
def test_ambiguity_gate():
 a={'score':.01,'converged':True,'side_assignment':[0,1],'oblique_assignment':[0,1]};b={**a,'score':.011,'side_assignment':[1,0]};assert decision([a,b])['status']=='ambiguous_correspondence' and not decision([a,b])['glb_export_allowed']
def test_export_roundtrip(asset,tmp_path):
 before=hashlib.sha256(asset.path.read_bytes()).hexdigest();q=asset.deform([1.05,1.08,.95,.025,.015,.01,-.01]);p=tmp_path/'test.glb';asset.export_diagnostic(q,p);s=trimesh.load(p,force='scene',process=False);assert len(s.graph.nodes_geometry)==9 and 'Frame' not in s.graph.nodes_geometry;assert max(s.extents)<.3
 for n in s.graph.nodes_geometry:
  _,g=s.graph[n];assert np.allclose(s.geometry[g].vertices,q[n]*.001,atol=1e-8);assert np.array_equal(s.geometry[g].faces,asset.mesh[n][1])
 b=p.read_bytes();j=json.loads(b[20:20+struct.unpack_from('<I',b,12)[0]]);assert j['materials']==asset.j['materials'];assert j['extras']['jigu_status']=='diagnostic_only_not_production';assert hashlib.sha256(asset.path.read_bytes()).hexdigest()==before
