import json,os,struct
from pathlib import Path
import numpy as np
from mesh77 import *
ROOT=Path(os.environ.get('V77_ROOT',Path(__file__).resolve().parent.parent));REF=json.loads((ROOT/'reference.json').read_text())
def test_contours():
 for name in ['lens_image_left','lens_image_right']:
  q=contour(REF[name]);assert q.shape==(128,2) and np.allclose(np.ptp(q,axis=0),[50,44]) and Polygon(q).is_valid
def test_bad_contour():
 import pytest
 with pytest.raises(ValueError):contour([[0,0]]*8)
def test_procedural_texture():
 a=texture(REF);assert a==texture(REF);im=Image.open(io.BytesIO(a));assert im.size==(512,512)
def test_geometry_and_attachment():
 a=Asset(ROOT/'templates/round_acetate.glb');parts,m,p,c,d=build77(a,REF);assert len(parts)==9 and all(x.is_watertight and x.is_winding_consistent for x in parts.values());assert np.isclose(dimensions(parts,d)['front_width_mm'],125);assert all(np.isclose(x['arc_length_mm'],145) for x in d.values());assert all(len(parts[n+'Temple'].vertices)==672 for n in ['Left','Right']);assert all(cross_screen(parts[n+'Rim'],parts['Bridge'])[0]>0 for n in ['Left','Right'])
def test_export(tmp_path):
 a=Asset(ROOT/'templates/round_acetate.glb');parts,m,p,c,d=build77(a,REF);out=tmp_path/'test.glb';export(a,parts,m,p,out);patch_glb(out,parts,REF);j=json.loads(out.read_bytes()[20:20+struct.unpack_from('<I',out.read_bytes(),12)[0]]);assert j['extras']['photo_reconstruction'] is False and j['extras']['multi_view_reconstruction'] is False;assert len(j['images'])==1 and len(j['materials'])==3;assert len(roundtrip(out,parts))==9
