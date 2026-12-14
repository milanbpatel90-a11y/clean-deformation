from v83 import *
from train83 import gate,decode_mask
from PIL import Image
import base64,io,pytest
ROOT=Path(__file__).resolve().parents[1]
def encode(a):
 b=io.BytesIO();Image.fromarray(a).save(b,format='PNG');return base64.b64encode(b.getvalue()).decode()
def test_tracker_preserved():assert sha(ROOT/'tracking_v792.zip')=='69cca54d63c675e10c00d2ea6592c99483ca6963f5a5e683aa61f27d027f14d4'
def test_class_schema():assert len(NAMES)==12 and len(set(NAMES))==12 and NAMES[0]=='background'
def test_review_manifest():
 m=json.loads((ROOT/'review83/manifest.json').read_text());assert len(m['rows'])==196;g={};hashes=set()
 for r in m['rows']:
  assert g.setdefault(r['group'],r['split'])==r['split'];assert r['source_sha256'] not in hashes;hashes.add(r['source_sha256']);assert r['status']=='pending_review';assert sha(ROOT/'review83/images'/(r['id']+'.jpg'))==r['review_image_sha256'];p=ROOT/'review83/proposals'/(r['id']+'.png');assert sha(p)==r['proposal_sha256'];im=cv2.imread(str(p),0);assert im.shape==(r['height'],r['width']) and np.isin(im,[*range(12),255]).all()
def test_no_unreviewed_training():
 m=json.loads((ROOT/'review83/manifest.json').read_text());a,r=gate(m,{'schema':'jigu.v83-approved/1','entries':[]});assert not a and not r['pilot_training_allowed']
def test_mask_decode():
 a=np.array([[0,1,2,255],[3,4,5,6]],np.uint8);assert np.array_equal(decode_mask(encode(a),4,2),a)
 with pytest.raises(AssertionError):decode_mask(encode(np.array([[17]],np.uint8)),1,1)
def test_clearance_cap():
 t=np.arange(128)*2*np.pi/128;left=np.c_[np.cos(t)*10-12,np.sin(t)*8];right=np.c_[np.cos(t)*10+12,np.sin(t)*8];a=np.vstack([left,right]);w,c=clearance_widths(None,left,a,3,lambda *args:(np.full(128,5.),1.));p=left+(left-left.mean(0))/np.linalg.norm(left-left.mean(0),axis=1)[:,None]*w[:,None];assert p[:,0].max()<=-.099999
 def test():pass
def test_yolo_pair_gate():
 m=np.zeros((160,400),np.uint8);cv2.ellipse(m,(100,80),(75,55),0,0,360,2,-1);cv2.ellipse(m,(290,80),(75,55),0,0,360,1,-1);obs={'box':(10,15,390,145)};assert yolo_lens_pair(obs,m) is not None;m[m==1]=0;assert yolo_lens_pair(obs,m) is None
def test_declared_unsupported():
 with pytest.raises(ValueError):reconstruct83([],[],ROOT/'never_created',None,declared_structure='rimless')
def test_structure_rank():
 a=Asset(ROOT/'templates/round_acetate.glb');b=Asset(ROOT/'templates/round_wire_metal.glb');assert template_family(a)[0]=='thick_full_rim_prior' and template_family(b)[0]=='thin_full_rim_prior'
def test_recovery_audit():
 r=json.loads((ROOT/'v83_report/final_audit.json').read_text());assert r['products']==8 and r['new_correct_view_exports']==5;assert r['correct_view_diagnostic_exports']==7 and r['quarantined_selected_exports']==2;assert all(x.get('watertight') and x.get('anchor_verified') for x in r['rows'] if x['status']=='diagnostic_export');assert not r['production_ready']
