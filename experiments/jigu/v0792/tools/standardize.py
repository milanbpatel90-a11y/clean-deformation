"""Only for the audited V7.8 Colab diagnostic asset. Do not infer anchors for arbitrary meshes."""
from pathlib import Path
import json, struct, hashlib
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'assets/source_v78.glb'
SHA='cacd4aab196907ea42cdb3f7bd68b2276554964606ddc0e7c0b47c376eb12181'
b=SRC.read_bytes(); assert hashlib.sha256(b).hexdigest()==SHA
magic,v,total,n,kind=struct.unpack_from('<4sIIII',b); assert (magic,v,total,kind)==(b'glTF',2,len(b),0x4e4f534a)
j=json.loads(b[20:20+n]); tail=b[20+n:]; assert struct.unpack_from('<I',tail,4)[0]==0x004e4942
assert j['extras']['units']=='metres' and j['extras']['production_ready'] is False
assert j['scene']==0 and len(j['scenes'])==1
nodes={x['name']:x for x in j['nodes']}; assert nodes['LM_LeftHinge']['translation'][0]>0>nodes['LM_RightHinge']['translation'][0]
bridge=j['accessors'][j['meshes'][nodes['Bridge']['mesh']]['primitives'][0]['attributes']['POSITION']]
# rear bridge surface at mid-height; NOT a measured nasal contact landmark
anchor=[0.,(bridge['min'][1]+bridge['max'][1])/2,bridge['min'][2]]
meta={'schema':'jigu.vto-fit/1','asset_status':'diagnostic_only','production_ready':False,'units':'m','up':'+Y','front':'+Z','named_left':'+X','anatomical_identity_verified':False,'bridge_anchor_node':'LM_BridgeFit','bridge_anchor_m':anchor,'bridge_anchor_evidence':'estimated from rear bridge bounding plane; verify physical contact','front_width_mm':125.,'nominal_temple_length_mm':145.,'hinge_left_m':nodes['LM_LeftHinge']['translation'],'hinge_right_m':nodes['LM_RightHinge']['translation'],'hinge_anchor_evidence':'existing V7.8 helper nodes; unverified physical pivots','material_policy':'preserve_gltf','source_sha256':SHA}
j['scenes'][0]['nodes'].append(len(j['nodes']));j['nodes'].append({'name':'LM_BridgeFit','translation':anchor,'extras':{'status':'estimated_not_verified'}});j['extras']['jigu_vto_fit']=meta
encoded=json.dumps(j,separators=(',',':'),ensure_ascii=True).encode();encoded+=b' '*((-len(encoded))%4)
out=struct.pack('<4sIIII',b'glTF',2,20+len(encoded)+len(tail),len(encoded),0x4e4f534a)+encoded+tail
(ROOT/'assets/jigu_v79.glb').write_bytes(out)
sidecar=dict(meta,glb_sha256=hashlib.sha256(out).hexdigest(),model_url='assets/jigu_v79.glb')
(ROOT/'assets/fit.json').write_text(json.dumps(sidecar,indent=2)+'\n')
print(json.dumps(sidecar,indent=2))
