from v8 import *
import pytest
ROOT=Path(__file__).resolve().parents[1]

def test_manifest_hashes():
 rows=list(csv.DictReader((ROOT/'verified.csv').open()));assert len(rows)==108;assert len(set(r['product_group'] for r in rows))==27;assert all(sha(ROOT/'fresh'/(r['image_id']+'.jpg'))==r['sha256'] for r in rows)
def test_template_inventory():
 aa=[Asset(p) for p in (ROOT/'templates').glob('*.glb')];assert len(aa)==11;assert all(a.overlap()['exact_alias'] for a in aa)
def test_background_rejection():
 with pytest.raises(ValueError,match='background'):foreground(np.zeros((200,300,3),np.uint8))
def test_front_aperture_detection():
 p=observe(ROOT/'fresh/real_000853.jpg');assert p['pair'] and len(p['pair']['polys'])==2

def test_view_order_invariance():
 obs=[observe(ROOT/'fresh'/f'real_{n:06d}.jpg') for n in range(853,857)];a,b,_,_=classify(obs);c,d,_,_=classify(obs[::-1]);assert a['path']==c['path'] and b['path']==d['path'];assert a['path'].endswith('000853.jpg') and b['path'].endswith('000855.jpg')
def test_side_identity_abstention():
 p=side_profile(observe(ROOT/'fresh/real_000855.jpg'));assert not p['identity_verified'] and p['coverage']>.66 and len(p['projected_paths_normalized'])==2

def test_sunglasses_abstention():
 obs=[observe(ROOT/'fresh'/f'real_{n:06d}.jpg') for n in range(981,985)];
 with pytest.raises(ValueError):classify(obs)

def test_warp_and_image_guided_rim():
 front=observe(ROOT/'fresh/real_000857.jpg');side=side_profile(observe(ROOT/'fresh/real_000859.jpg'));a=Asset(ROOT/'templates/panto_acetate.glb');from solver73 import resample
 warp=Warp(a,np.array([resample(p,128,True) for p in front['pair']['polys']]));q,h=warp.apply();assert checks(a,q)['pass_local_checks'];parts,mats,pivots,details=native_parts(a,q,h,side,front);assert len(parts)==9;assert all(p.is_watertight and p.is_winding_consistent for p in parts.values());assert any(d['rim_ray_support_fraction']>.45 and d['rim_radial_width_mm_assumed_range'][1]>d['rim_radial_width_mm_assumed_range'][0] for d in details.values())

def test_batch_rejections():
 r=json.loads((ROOT/'report/summary.json').read_text());assert r['statuses']=={'diagnostic_export':24,'rejected':3};assert r['exports_both_correct']==24;assert not r['production_ready']

def test_refined_output_gate():
 r=json.loads((ROOT/'refined/summary.json').read_text())['results'];assert len(r)==24
 for x in r:
  assert x['status']=='diagnostic_export' and not x['production_ready'];a=x['attempts'][-1];assert not a.get('missing_attachments') and a['mesh_screen']['unexpected_cross_component_flags']==a['mesh_screen']['intra_component_flags']==0

def test_all_exported_models_reopen():
 r=json.loads((ROOT/'refined/export_audit.json').read_text());assert r['exports']==24 and r['all_reopened'];assert all(x['all_watertight'] and x['anchor_matches'] and x['vertices']==2722 and x['faces']==5416 for x in r['results'])

def test_refinement_improved_proxy():
 k='front_frame_foreground_iou_outside_fitted_lens';a={x['group']:x[k] for x in json.loads((ROOT/'report/export_audit.json').read_text())['results']};b={x['group']:x[k] for x in json.loads((ROOT/'refined/export_audit.json').read_text())['results']};assert a.keys()==b.keys() and all(b[g]>a[g] for g in a)
