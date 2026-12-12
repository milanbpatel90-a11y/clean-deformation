from contour75 import *
from solver73 import lens_pair,project,resample
from PIL import Image,ImageDraw
import csv,sys,os,platform,trimesh
from collections import Counter
from validate75 import asset_screen

def run(root,out):
 root,out=Path(root),Path(out);out.mkdir(parents=True,exist_ok=False);(out/'overlays').mkdir();rows={r['image_id']:r for r in csv.DictReader((root/'pilot.csv').open())};old={r['image_id']:r for r in json.loads((root/'baseline/results.json').read_text())};v72={r['image_id']:r for r in json.loads((root/'v72/results.json').read_text())};v73=json.loads((root/'v73_products.json').read_text());assert len(rows)==len(old)==len(v72)==72
 for i,r in rows.items():assert sha(root/r['image'])==r['image_sha256']==old[i]['image_sha256']==v72[i]['image_sha256']
 assets={};audit={}
 for p in sorted((root/'templates').glob('*.glb')):
  try:
   a=Asset(p);reg=a.registry();assert reg['overlap']['exact_alias'];assets[p.stem]=a;audit[p.stem]={**reg,'side_convention':'named_left_positive_x' if a.mesh['LeftLens'][0][:,0].mean()>0 else 'named_left_negative_x','source_status':'archived_prototype_not_approved'}
  except Exception as e:audit[p.stem]={'rejected':str(e)}
 dump(out/'template_audit.json',audit)
 def evidence(i):
  r=rows[i];im=cv2.imread(str(root/r['image']));h,w=im.shape[:2];p=root/'teachers'/i/'gd_lenses.png';assert sha(p)==old[i]['teacher_hashes']['lenses'];mask=cv2.imread(str(p),0);assert mask.shape==(h,w);pair=lens_pair(mask);paths=[]
  for p in v72[i]['landmark_paths']:
   if p['landmarks']['status']!='oriented_visible_path_candidate':continue
   f=root/'v72/recovered_regions'/f"{i}_{p['region']}.png" if p['source']=='raster_recovery' else root/'baseline/images'/i/old[i]['mask_files'][p['region']]['file'];assert sha(f)==p['support_mask_sha256'];xy=np.asarray(p['centerline_xy']);s=cv2.imread(str(f),0);ix=xy.astype(int);assert s.shape==(h,w) and (ix>=0).all() and (ix[:,0]<w).all() and (ix[:,1]<h).all() and (s[ix[:,1],ix[:,0]]>0).all();paths.append(resample(xy,32)/w)
  return im,w,pair/w if pair is not None else None,paths
 results={};preview=[];export=None
 for g,p in v73.items():
  r={'status':'missing_front_scaffold','production_ready':False,'physical_mm':None,'anatomical_identity':None};results[g]=r
  if not p.get('scaffold') or not p.get('front_image'):continue
  i=p['front_image'];im,w,obs,_=evidence(i)
  if obs is None:continue
  ranks=sorted([{'template':n,'score':ranking(a,obs)} for n,a in assets.items()],key=lambda x:x['score']);r.update({'rankings':ranks,'front_image':i,'ranking_type':'front_lens_outline_only_not_verified_family','status':'no_safe_contour_warp','warp_attempts':[]})
  for rank in ranks[:3]:
   a=assets[rank['template']];rec={'template':rank['template']};r['warp_attempts'].append(rec)
   try:
    warp=Warp(a,obs);q,helpers=warp.apply();before=ious(a,{n:v for n,(v,f,p) in a.mesh.items()},warp.target);after=ious(a,q,warp.target);c=checks(a,q);rec.update({'before_iou':before,'after_iou':after,'checks':c})
    if not c['pass_local_checks'] or np.mean(after)<np.mean(before):rec['status']='local_geometry_or_iou_rejected';continue
   except Exception as e:rec.update({'status':'warp_rejected','reason':str(e)});continue
   rec['status']='front_contour_candidate';r.update({'status':'front_contour_candidate','template':rank['template'],'before_iou':before,'after_iou':after,'local_checks':c,'native_extents':dimensions(a,q)});break
  else:continue
  oo=obs.reshape(-1,2).copy();oo[:,1]*=-1;cen=(oo.min(0)+oo.max(0))/2;span=np.ptp(oo[:,0]);origin=np.array(a.registry()['origin'])[:2];native=a.registry()['lens_span']
  def to_px(x):
   z=(x-origin)/native*span+cen;z[:,1]*=-1;return np.rint(z*w).astype(np.int32)
  for label,mesh in [('before',{n:v for n,(v,f,_) in a.mesh.items()}),('after',q)]:
   canvas=im.copy()
   for n in lens_names(a):cv2.polylines(canvas,[to_px(hull(mesh[n][:,:2]))],True,(200,40,180),3,cv2.LINE_AA)
   for o in obs:cv2.polylines(canvas,[np.rint(o*w).astype(np.int32)],True,(0,200,0),3,cv2.LINE_AA)
   cv2.imwrite(str(out/'overlays'/f'{i}_{label}.jpg'),cv2.resize(canvas,(700,round(700*canvas.shape[0]/w))))
  preview.append((i,rank['template'],before,after))
  if export is None or np.mean(after)>export[0]:export=(np.mean(after),a,q,helpers,g)
  if p.get('joint'):
   try:
    _,_,ob,op=evidence(p['oblique_image']);_,_,_,sp=evidence(p['side_image']);assert ob is not None and len(op)==len(sp)==2
    b=warp_asset(a,q,helpers);opts=fit(b,obs,ob,op,sp);best=opts[0];d=decision(opts);final=b.deform(best['shape']);r.update({'status':d['status'],'joint':{'best':best,'assignment_gap':d.get('alternative_assignment_gap'),'all_hypotheses':opts,'final_mesh_checks':checks(a,final),'v73_score':p['joint']['best']['score']}})
   except Exception as e:r['joint_error']=str(e);r['status']='joint_fit_failed'
  print(g,r['status'],r.get('template'),round(float(np.mean(before)),3),round(float(np.mean(after)),3),flush=True);dump(out/'products.json',results)
 if export:
  _,a,q,h,g=export;actual=dimensions(a,q);scaled,cal=calibrate(a,q,{'verified':True,'units':'mm','evidence_id':'synthetic_width_test_not_physical','front_width':actual['front_width']*1.03,'independent_dimensions':{'lens_width_image_left':actual['lens_width_image_left']*1.03}})
  a.export_diagnostic(scaled,out/'diagnostic_contour_mesh.glb');import struct
  path=out/'diagnostic_contour_mesh.glb';raw=path.read_bytes();n=struct.unpack_from('<I',raw,12)[0];j=json.loads(raw[20:20+n]);tail=raw[20+n:]
  for node in j['nodes']:
   if node.get('name') in h:node['matrix'][12:15]=(h[node['name']]*cal['scale']*.001).tolist()
  j['extras'].update({'calibration_type':'synthetic_width_test','production_ready':False,'product_group_candidate':g});js=json.dumps(j,separators=(',',':')).encode();js+=b' '*((-len(js))%4);path.write_bytes(struct.pack('<4sII',b'glTF',2,20+len(js)+len(tail))+struct.pack('<II',len(js),0x4e4f534a)+js+tail)
  source_screen=asset_screen(a,{n:v for n,(v,f,p) in a.mesh.items()});export_screen=asset_screen(a,scaled);dump(out/'intersection_screen.json',{'scope':'within-component nonadjacent triangle intersection or touching; excludes coordinate-sharing faces, not full certification','source':source_screen,'diagnostic':export_screen,'cross_component_checked':False});scene=trimesh.load(path,force='scene',process=False);active=[scene.geometry[scene.graph[node][1]] for node in scene.graph.nodes_geometry];dump(out/'diagnostic_validation.json',{'product_group_candidate':g,'template':a.path.name,'synthetic_calibration':cal,'mesh_checks':checks(a,scaled),'active_meshes':len(active),'active_vertices':sum(len(m.vertices) for m in active),'active_triangles':sum(len(m.faces) for m in active),'watertight_meshes':sum(m.is_watertight for m in active),'production_ready':False,'official_validator_run':False})
 if preview:
  canvas=Image.new('RGB',(1000,len(preview)*300+40),'white');d=ImageDraw.Draw(canvas);d.text((12,12),'V7.5 | Purple: mesh lens outline; green: teacher contour | BEFORE / AFTER',fill='black')
  for k,(i,n,b,a) in enumerate(preview):
   y=40+k*300;d.text((10,y),f'{i} | {n} | IoU {np.mean(b):.3f} -> {np.mean(a):.3f}',fill='black')
   for j,s in enumerate(['before','after']):
    x=Image.open(out/'overlays'/f'{i}_{s}.jpg');x.thumbnail((490,275));canvas.paste(x,(j*500,y+20))
  canvas.save(out/'front_contour_preview.jpg',quality=88)
 dump(out/'products.json',results);summary={'verified_images':len(rows),'products':len(results),'assets_audited':len(audit),'assets_eligible_experimental':len(assets),'ranked_products':sum('rankings'in r for r in results.values()),'front_candidates':sum('after_iou'in r for r in results.values()),'joint_attempts':sum('joint'in r for r in results.values()),'joint_hypotheses':sum(len(r.get('joint',{}).get('all_hypotheses',[])) for r in results.values()),'status_counts':dict(Counter(r['status'] for r in results.values())),'production_glbs':0,'diagnostic_glbs':int(export is not None),'fresh_benchmark':False,'real_metric_calibration':False,'environment':'colab' if 'COLAB_RELEASE_TAG' in os.environ else 'local_cpu','python':platform.python_version()};dump(out/'summary.json',summary);print(summary,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
