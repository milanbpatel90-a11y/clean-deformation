import pytest, numpy as np
from pathlib import Path
from mesh76 import *
from run76 import roundtrip
ROOT=Path(__file__).resolve().parents[1]
@pytest.fixture(scope='module')
def a():return Asset(ROOT/'templates/round_acetate.glb')
@pytest.fixture(scope='module')
def b(a):return build(a)
def test_dimensions(b):
 p,_,_,_,d,s=b;q=dimensions(p,d);assert q['front_width_mm']==pytest.approx(125);assert q['lens_width_mm']==pytest.approx([50,50]);assert q['lens_height_mm']==pytest.approx([44,44]);assert q['inter_lens_gap_mm']==pytest.approx(19);assert all(x==pytest.approx(145) for x in q['temple_centerline_arc_mm'].values())
def test_rebuilt_shells(b):
 p=b[0];assert len(p)==9 and 'Frame' not in p;assert all(x.is_watertight and x.is_winding_consistent and x.volume>0 and len(x.split(only_watertight=False))==1 for x in p.values());assert all(np.min(x.area_faces)>1e-9 for x in p.values())
def test_temple_resolution(b):
 p,_,_,_,d,_=b;assert all(len(p[s+'Temple'].vertices)>=650 and d[s]['root_ring_shift_error_mm']<1e-9 for s in ['Left','Right'])
def test_asymmetric_deformation(a,b):
 p,_,h,c,d,_=build(a,drop_mm={'Left':4.},splay_mm={'Left':2.});assert np.allclose(c['Right'],b[3]['Right']);assert np.allclose(c['Left'][0],b[3]['Left'][0]);assert c['Left'][-1,1]<b[3]['Left'][-1,1]-3.9;assert d['Left']['arc_length_mm']==pytest.approx(145)
def test_lens_seat(b):
 for x in b[-1].values():assert x['lens_edge_to_inner_rim_radial_mm']==pytest.approx([.2,.2],abs=1e-5);assert x['outer_to_inner_radial_mm']==pytest.approx([3.2,3.2],abs=1e-5)
def test_screen(b):
 r=validate(b[0]);assert r['intra_component_flags']==0 and r['unexpected_cross_component_flags']==0 and not r['production_ready'];assert any(x['surface_contact_or_intersection_pairs']>0 for x in r['cross_component_pairs'])
def test_export(a,b,tmp_path):
 f=tmp_path/'test.glb';export(a,b[0],b[1],b[2],f);assert len(roundtrip(f,b[0]))==9;raw=f.read_bytes();n=struct.unpack_from('<I',raw,12)[0];j=json.loads(raw[20:20+n]);assert len(j['meshes'])==9 and j['extras']['physical_ground_truth'] is False

def test_reject_targets(a):
 with pytest.raises(ValueError):build(a,{**TARGET,'front_width':155})
def test_source_unchanged(a):assert sha(a.path)=='9947bb1e19395b76d3039fab066d8fedad592f28221c5936eca5130bd06c473b'
