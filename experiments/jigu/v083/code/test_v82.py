from audit82 import *
from bridge82 import solid_polygon
from shapely import Polygon
import zipfile
ROOT=Path(__file__).resolve().parents[1]
def test_tracking_archive():assert sha(ROOT/'tracking_v792.zip')=='69cca54d63c675e10c00d2ea6592c99483ca6963f5a5e683aa61f27d027f14d4'
def test_solid_polygon():
 p=Polygon([(0,0),(4,0),(4,2),(2,3),(0,2)]);m=solid_polygon(p,-1,1);assert m.is_watertight and m.is_winding_consistent and abs(m.volume-2*p.area)<1e-6

def test_manifest_separation():
 def read(p):return list(csv.DictReader((ROOT/p).open()))
 old_groups={r['product_group'] for p in ['verified.csv','additional.csv','model63/training62.csv'] for r in read(p)};new=read('novel.csv');assert len(new)==32 and len({r['product_group'] for r in new})==8 and not ({r['product_group'] for r in new}&old_groups);assert all(sha(ROOT/'novel'/(r['image_id']+'.jpg'))==r['sha256'] for r in new)
def test_mask_provenance():
 rows=json.loads((ROOT/'cached_masks/provenance.json').read_text());assert len(rows)==140;assert all(sha(ROOT/'cached_masks'/Path(n).with_suffix('.png'))==r['mask_sha256'] for n,r in rows.items())
def test_checkpoint():
 import torch
 st=torch.load(ROOT/'model63/best.pt',map_location='cpu',weights_only=True);assert st['architecture']=='ResNet18_UNet_full_resolution_skip';assert sha(ROOT/'model63/training62.csv')==st['training_manifest_sha256']
def test_recovery_modes():
 a=json.loads((ROOT/'v82_report/123_spl8296/report.json').read_text());b=json.loads((ROOT/'v82_report/15_smt6489/report.json').read_text());assert a['automatic_status']=='rejected' and a['declared_front'] and a['front_correct'] and a['side_correct'];assert b['automatic_status']=='diagnostic_export' and b['automatic_front_correct'] and b['automatic_side_correct'] and not b['declared_front']
def test_export_gate():
 s=json.loads((ROOT/'v82_report/summary.json').read_text());assert len(s['results'])==43 and not s['production_ready'];
 for r in s['results']:
  d=ROOT/'v82_report'/r['product_group'].replace('/','_');assert (d/'diagnostic.glb').exists()==(r['status']=='diagnostic_export');assert not r['production_ready'];
  if r['status']=='diagnostic_export':
   assert sha(d/'diagnostic.glb')==r['fit_metadata']['glb_sha256'];assert not r['attempts'][-1]['missing_attachments'];assert not r['fit_metadata']['anatomical_identity_verified'];assert (d/'front_component_labels.png').exists();j,b=parse(d/'diagnostic.glb');assert check_texture(j,b)[1]>=2
   if r.get('bridge_stage2',{}).get('selected'):
    s2=r['bridge_stage2'];assert s2['after_proxy']>s2['before_proxy']+.001-1e-9 and s2['screen']['unexpected_cross_component_flags']==0 and s2['screen']['intra_component_flags']==0

def test_audit():
 a=json.loads((ROOT/'v82_report/export_audit.json').read_text());assert a['total_products']==43 and a['exports']==len(a['results']) and all(v['watertight_components']==9 and v['fit_contract_anchor'] for v in a['results']);assert not a['photorealism_verified'] and a['verified_anatomical_identity']==0
