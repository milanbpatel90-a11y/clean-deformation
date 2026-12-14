import json,os
from pathlib import Path
import numpy as np
import pytest
from reconstruct78 import *
ROOT=Path(os.environ.get('V78_ROOT',Path(__file__).resolve().parent.parent));R=ROOT/'report'
@pytest.fixture(scope='module')
def output(tmp_path_factory):
 p=tmp_path_factory.mktemp('v78');r=main(ROOT,p);return p,r

def test_hashes():
 im,m=load_refs(ROOT);assert len(im)==3 and all(v.shape[0]>400 for v in im.values())
def test_front():
 im,_=load_refs(ROOT);e,p,_=front_evidence(im['front'],json.loads((ROOT/'reference.json').read_text()));assert all(x['observed_rays']>=120 and len(x['points'])==128 for x in e.values());assert len(p)==5

def test_side():
 im,_=load_refs(ROOT);s,_=side_evidence(im['side']);p=np.array(s['centerline_px']);assert s['observed_columns']>=250 and np.all(np.diff(p[:,0])<0) and p[-1,1]-p[0,1]>200

def test_dimensions(output):
 _,r=output;g=r['geometry'];assert abs(g['front_width_mm']-125)<1e-6 and np.allclose(g['lens_width_mm'],50) and np.allclose(g['lens_height_mm'],44) and np.isclose(g['inter_lens_gap_mm'],19);assert all(np.isclose(v,145) for v in g['temple_centerline_arc_mm'].values())
def test_curved_temple(output):
 _,r=output;assert all(25<v['distal_drop_mm']<40 and v['mirrored_prior'] for v in r['temples'].values());assert all(r['validation']['parts'][n]['vertices']==672 for n in ['LeftTemple','RightTemple'])
def test_mesh_screen(output):
 _,r=output;v=r['validation'];assert v['intra_component_flags']==0 and v['unexpected_cross_component_flags']==0;assert all(m['watertight'] and m['winding_consistent'] and m['zero_area_triangles']==0 for m in v['parts'].values())

def test_export_gate(output):
 p,r=output;assert not r['production_ready'];f=p/'Jigu_V78_Image_Driven_Diagnostic.glb';raw=f.read_bytes();n=struct.unpack_from('<I',raw,12)[0];j=json.loads(raw[20:20+n]);assert not j['extras']['multi_view_reconstruction'] and not j['extras']['production_ready'] and j['extras']['missing_adjustable_nosepads'];assert sha(f)==r['sha256'] and len(r['roundtrip'])==9
