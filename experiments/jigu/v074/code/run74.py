from mesh74 import *
import csv,sys,platform,os
from collections import Counter

def run(root,asset,out):
 root,out=Path(root),Path(out);out.mkdir(parents=True,exist_ok=True);(out/'overlays').mkdir(exist_ok=True);a=Asset(asset);r=a.registry();dump(out/'registry.json',r);rows={x['image_id']:x for x in csv.DictReader((root/'pilot.csv').open())};v72={x['image_id']:x for x in json.loads((root/'v72/results.json').read_text())};v73=json.loads((root/'v73_products.json').read_text());old={x['image_id']:x for x in json.loads((root/'baseline/results.json').read_text())};assert len(rows)==len(v72)==len(old)==72
 for i,row in rows.items():assert sha(root/row['image'])==row['image_sha256']==v72[i]['image_sha256']==old[i]['image_sha256']
 def evidence(i,lenses=False):
  row=rows[i];im=cv2.imread(str(root/row['image']));h,w=im.shape[:2];p=root/'teachers'/i/'gd_lenses.png';assert sha(p)==old[i]['teacher_hashes']['lenses'];mask=cv2.imread(str(p),0);assert mask.shape==(h,w);pair=lens_pair(mask) if lenses else None;paths=[]
  for p in v72[i]['landmark_paths']:
   if p['landmarks']['status']!='oriented_visible_path_candidate':continue
   f=root/'v72/recovered_regions'/f"{i}_{p['region']}.png" if p['source']=='raster_recovery' else root/'baseline/images'/i/old[i]['mask_files'][p['region']]['file'];assert sha(f)==p['support_mask_sha256'];s=cv2.imread(str(f),0);xy=np.array(p['centerline_xy']);ix=xy.astype(int);assert s.shape==(h,w) and (ix>=0).all() and (ix[:,0]<w).all() and (ix[:,1]<h).all() and (s[ix[:,1],ix[:,0]]>0).all();paths.append(resample(xy,32)/w)
  return im,w,pair/w if pair is not None else None,paths
 result={}
 for g,p in v73.items():
  rr={'status':'not_eligible_in_v73','production_ready':False,'metric_dimensions':None,'anatomical_identity':None};result[g]=rr
  if not p.get('joint'):continue
  ff,fw,f,_=evidence(p['front_image'],True);oi,ow,o,op=evidence(p['oblique_image'],True);si,sw,_,sp=evidence(p['side_image']);assert f is not None and o is not None and len(op)==len(sp)==2
  opts=fit(a,f,o,op,sp);best=opts[0];d=decision(opts);q=a.deform(best['shape']);valid=a.validate(q);rr.update({'status':d['status'],'best':best,'assignment_gap':d.get('alternative_assignment_gap'),'all_hypotheses':opts,'mesh_validation':valid,'source_v73_score':p['joint']['best']['score'],'template_family_match_verified':False,'diagnostic_product_glb_exported':False});nq=normalized(a,q);c=curves(a,nq)
  for im,w,pose,paths,i in [(ff,fw,best['front_pose'],[],p['front_image']),(oi,ow,best['oblique_pose'],op,p['oblique_image']),(si,sw,best['side_pose'],sp,p['side_image'])]:
   for name,(v,faces,_) in a.mesh.items():
    if name=='Frame':continue
    xy=np.rint(project(nq[name],pose)*w).astype('int32');col=(0,160,255) if 'Temple' in name else (230,80,180)
    if 'Lens' in name:cv2.polylines(im,[np.rint(contour(nq[name],pose)*w).astype('int32')],True,col,3,cv2.LINE_AA)
    elif 'Temple' in name:cv2.polylines(im,[xy[ConvexHull(xy).vertices]],True,col,2,cv2.LINE_AA)
    elif name.endswith('Hinge'):cv2.circle(im,tuple(xy.mean(0).astype(int)),6,(0,0,255),-1)
   for path in paths:cv2.polylines(im,[np.rint(path*w).astype('int32')],False,(255,220,0),4,cv2.LINE_AA)
   if paths:
    for path in project(c,pose):cv2.polylines(im,[np.rint(path*w).astype('int32')],False,(0,160,255),4,cv2.LINE_AA)
   cv2.imwrite(str(out/'overlays'/f'{i}.jpg'),cv2.resize(im,(800,round(800*im.shape[0]/w))))
  print(g,rr['status'],best['score'],flush=True);dump(out/'products.json',result)
 shape=[1.05,1.08,.95,.025,.015,.01,-.01];q=a.deform(shape);vr=a.validate(q);a.export_diagnostic(q,out/'diagnostic_mesh_smoke_test.glb');dump(out/'diagnostic_validation.json',{'shape':shape,'validation':vr,'calibration':False,'source_asset':r['source_file'],'test_only':True});dump(out/'products.json',result)
 summary={'images_hash_verified':len(rows),'products':len(result),'joint_attempts':sum('best'in x for x in result.values()),'hypotheses':sum(len(x.get('all_hypotheses',[])) for x in result.values()),'status_counts':dict(Counter(x['status'] for x in result.values())),'production_glbs':0,'diagnostic_glbs':1,'fresh_benchmark':False,'execution_environment':'colab' if 'COLAB_RELEASE_TAG' in os.environ else 'local_cpu','python':platform.python_version(),'source_asset_sha256':sha(asset),'v73_products_sha256':sha(root/'v73_products.json')};dump(out/'summary.json',summary);print(summary)
if __name__=='__main__':run(*sys.argv[1:])
