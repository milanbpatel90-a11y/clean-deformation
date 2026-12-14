from v83 import *
from audit82 import parse,check_texture
from collections import Counter
import sys

def audit(root):
 root=Path(root);rows=[];recovery=[]
 for f in sorted((root/'v83_report').glob('*/result.json')):
  r=json.loads(f.read_text());d=f.parent;g=r['product_group'];r['visual_gate']='diagnostic_only; independent fidelity pending'
  if g in ['173/luspl00930','214/luspl00885']:
   p=d/'guided_thick'/'report.json';a=json.loads(p.read_text());recovery.append({'product':g,'thick_template_trial':a['status'],'template':a.get('selected_template'),'reason':a.get('reason'),'side_method':a.get('side_profile',{}).get('method'),'guided':True})
   if g=='173/luspl00930' and a['status']=='diagnostic_export':r.update(status=a['status'],file=str((p.parent/'diagnostic.glb').relative_to(root)),selected_correct=True,template=a['selected_template'],front=a['front'],side=a['side'],mode='catalog-confirmed front/side and visually declared thick-rim construction',reason=None)
  if g in ['214/luspl00885','362/spl9020']:r['visual_gate']='quarantine: thick frame reconstructed from thin template; visually incompatible'
  if r.get('file') and r['status']=='diagnostic_export':
   p=root/r['file'];m=json.loads(p.with_suffix('.fit.json').read_text());assert sha(p)==m['glb_sha256'];j,b=parse(p);ims,tx=check_texture(j,b);sc=trimesh.load(p,force='scene');parts={n:trimesh.Trimesh(g.vertices*1000,g.faces,process=False) for n,g in sc.geometry.items()};assert len(parts)==9;assert all(g.is_watertight and g.is_winding_consistent for g in parts.values());anchor=next(n['translation'] for n in j['nodes'] if n.get('name')==m['bridge_anchor_node']);assert np.allclose(anchor,m['bridge_anchor_m'],atol=1e-6,rtol=0);r.update(sha256=sha(p),vertices=sum(len(g.vertices) for g in parts.values()),triangles=sum(len(g.faces) for g in parts.values()),components=len(parts),watertight=True,textures=tx,anchor_verified=True)
  rows.append(r)
 out={'products':len(rows),'new_products':sum(r['set']=='new_archived' for r in rows),'new_correct_view_exports':sum(r['set']=='new_archived' and r['selected_correct'] for r in rows),'guided_recovery':recovery,'correct_view_diagnostic_exports':sum(r['selected_correct'] for r in rows),'quarantined_selected_exports':sum(r['visual_gate'].startswith('quarantine') for r in rows),'rows':rows,'tracking_sha256':sha(root/'tracking_v792.zip'),'production_ready':False};write(root/'v83_report/final_audit.json',out);print({k:v for k,v in out.items() if k!='rows'});return out
if __name__=='__main__':audit(Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve())
