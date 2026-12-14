from v81 import *
import pytest,zipfile
ROOT=Path(__file__).resolve().parents[1]
def test_additional_manifest():
 a=list(csv.DictReader((ROOT/'additional.csv').open()));old={r['product_group'] for r in csv.DictReader((ROOT/'verified.csv').open())};tr={r['product_group'] for r in csv.DictReader((ROOT/'model63/training62.csv').open())};assert len(a)==32 and len({r['product_group'] for r in a})==8;assert not ({r['product_group'] for r in a}&(old|tr));assert all(sha(ROOT/'additional'/(r['image_id']+'.jpg'))==r['sha256'] for r in a)
def test_opaque_pair_black():
 o=ORIGINAL_OBSERVE(ROOT/'fresh/real_000981.jpg');p=opaque_pair(o);assert p and p['source']=='opaque_lobe_gradient_inset';assert p['polys'][1][:,0].min()>p['polys'][0][:,0].max()
def test_opaque_pair_gradient():
 o=ORIGINAL_OBSERVE(ROOT/'fresh/real_000993.jpg');assert opaque_pair(o)
def test_not_opaque_side():assert opaque_pair(ORIGINAL_OBSERVE(ROOT/'fresh/real_000995.jpg')) is None
def test_tracking_archive_identity():assert sha(ROOT/'tracking_v792.zip')=='69cca54d63c675e10c00d2ea6592c99483ca6963f5a5e683aa61f27d027f14d4'
def test_checkpoint_integrity():
 import torch
 state=torch.load(ROOT/'model63/best.pt',map_location='cpu',weights_only=True);assert state['architecture']=='ResNet18_UNet_full_resolution_skip' and state['size']==640;assert sha(ROOT/'model63/training62.csv')==state['training_manifest_sha256']
def test_report_outputs():
 s=json.loads((ROOT/'v81_report/summary.json').read_text());assert len(s['results']) in (11,35) and not s['production_ready'];assert all(not r['production_ready'] for r in s['results']);assert len({r['product_group'] for r in s['results']})==len(s['results']);
 for r in s['results']:
  d=ROOT/'v81_report'/r['product_group'].replace('/','_');assert (d/'diagnostic.glb').exists()==(r['status']=='diagnostic_export')
  if r['status']=='diagnostic_export':assert sha(d/'diagnostic.glb')==json.loads((d/'diagnostic.fit.json').read_text())['glb_sha256'];assert not r['attempts'][-1]['missing_attachments']
def test_export_reopen():
 a=json.loads((ROOT/'v81_report/export_audit.json').read_text());s=json.loads((ROOT/'v81_report/summary.json').read_text());assert a['exports']==sum(r['status']=='diagnostic_export' for r in s['results']);assert all(r['watertight_components']==9 and r['anchor_matches'] for r in a['results'])
def test_ai_observation_provenance():
 s=json.loads((ROOT/'v81_report/summary.json').read_text());n=0
 for r in s['results']:
  for name,v in r['AI_observations'].items():
   if v is None:continue
   assert sha(ROOT/'ai_masks'/Path(name).with_suffix('.png'))==v['mask_sha256'];n+=1
 assert n>=40
