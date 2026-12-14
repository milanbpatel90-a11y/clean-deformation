import json,cv2,numpy as np,pytest
from pathlib import Path
from annotate831 import sha,proposal
ROOT=Path(__file__).parent;O=ROOT/'review83';N=ROOT/'review831';M=json.loads((N/'manifest.json').read_text());OLD=json.loads((O/'manifest.json').read_text());R=M['rows']
def test_count():assert len(R)==196 and len({r['id'] for r in R})==196 and len({r['group'] for r in R})==49
def test_splits():
 a={}
 for r in R:assert a.setdefault(r['group'],r['split'])==r['split']
 assert [(r['id'],r['split']) for r in R]==[(r['id'],r['split']) for r in OLD['rows']]
def test_provenance():
 for r,o in zip(R,OLD['rows']):
  assert r['review_image_sha256']==o['review_image_sha256']==sha(N/'images'/f"{r['id']}.jpg")
  assert r['hint_sha256']==o['hint_sha256']==sha(N/'hints'/f"{r['id']}.png")
def test_masks():
 for r in R:
  p=N/'proposals'/f"{r['id']}.png";m=cv2.imread(str(p),0);assert sha(p)==r['proposal_sha256'] and m.shape==(r['height'],r['width']) and np.isin(m,[*range(12),255]).all();assert sum(r['qa']['class_pixels'].values())==m.size
  for c in range(12):assert (m==c).sum()==r['qa']['class_pixels'][str(c)]
def test_regions():
 for r in R:
  p=N/'regions'/f"{r['id']}.png";a=cv2.imread(str(p),0);assert sha(p)==r['region_sha256'] and a.shape==(r['height'],r['width']);assert set(np.unique(a))-{0}=={q['id'] for q in r['qa']['regions']};assert all((a==q['id']).sum()==q['pixels'] for q in r['qa']['regions'])
def test_no_autoapproval():assert all(r['status']=='pending_review' and not r['qa']['approved'] for r in R)
def test_side_identity():assert all(r['qa']['assigned_pixels']==0 for r in R if r['view']=='2')
def test_rear_identity():assert all(r['qa']['class_pixels']['6']==r['qa']['class_pixels']['7']==0 for r in R if r['view']=='3')
def test_user_example():
 r=next(r for r in R if r['id']=='real_000562');assert r['qa']['old_assigned']==0 and all(r['qa']['class_pixels'][str(c)]>0 for c in range(1,6))
def test_unreviewed_gate():
 import sys;sys.path.insert(0,str(ROOT/'code'));from train83 import gate
 _,q=gate(M,{'schema':'jigu.v83-approved/1','entries':[]});assert q['approved_images']==0 and not q['pilot_training_allowed']
def test_external_evidence_interface():
 r=next(r for r in OLD['rows'] if r['id']=='real_000562');im=cv2.imread(str(O/'images'/f"{r['id']}.jpg"));old=cv2.imread(str(O/'proposals'/f"{r['id']}.png"),0);hint=cv2.imread(str(O/'hints'/f"{r['id']}.png"),0);z=np.zeros_like(old,dtype=bool);m,regions,q=proposal(im,old,hint,r,{'sam_pad':z,'gd_lens':z,'sam_full':z});assert m.shape==old.shape and not q['approved']
