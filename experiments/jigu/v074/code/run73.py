from pathlib import Path
import csv,json,hashlib,sys,platform,argparse,os
from collections import Counter
import numpy as np,cv2
from solver73 import *

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))
def execute(root,out):
    root,out=Path(root),Path(out);out.mkdir(parents=True,exist_ok=False);(out/'overlays').mkdir();cv2.setNumThreads(2)
    rows=list(csv.DictReader((root/'pilot.csv').open())); records=json.loads((root/'v72/results.json').read_text()); baseline=json.loads((root/'baseline/results.json').read_text());by={r['image_id']:r for r in records};old={r['image_id']:r for r in baseline};assert len(rows)==len(by)==len(old)==72
    views={};groups={}
    for r in rows:
        i=r['image_id'];v=by[i];b=old[i];assert all(r[k]==v[k]==b[k] for k in ('image_sha256','product_group','category','catalog_view','split'));f=root/r['image'];assert sha(f)==r['image_sha256'];im=cv2.imread(str(f));assert im is not None;h,w=im.shape[:2]
        m=root/'teachers'/i/'gd_lenses.png';assert sha(m)==b['teacher_hashes']['lenses'];mask=cv2.imread(str(m),0);assert mask.shape==(h,w) and np.isin(mask,[0,255]).all()
        paths=[];ids=[]
        for p in v['landmark_paths']:
            f=root/'v72/recovered_regions'/f"{i}_{p['region']}.png" if p['source']=='raster_recovery' else root/'baseline/images'/i/b['mask_files'][p['region']]['file'];assert sha(f)==p['support_mask_sha256'];s=cv2.imread(str(f),0);xy=np.array(p['centerline_xy']);ix=xy.astype(int);assert s.shape==(h,w) and (ix>=0).all() and (ix[:,0]<w).all() and (ix[:,1]<h).all() and (s[ix[:,1],ix[:,0]]>0).all()
            if p['landmarks']['status']=='oriented_visible_path_candidate':paths.append(resample(xy,32)/w);ids.append(p['region'])
        route=v['route']['view'];pair=lens_pair(mask) if route in ('front','oblique') and route==r['catalog_view'] else None
        views[i]={'row':r,'route':route,'w':w,'h':h,'pair':pair,'paths':paths,'region_ids':ids};groups.setdefault(r['product_group'],[]).append(i)
    products={}; poses=[]; npaths=sum(len(x['paths']) for x in views.values())
    for g,ids in sorted(groups.items()):
        z=[views[i] for i in ids];front=[x for x in z if x['route']=='front' and x['pair'] is not None];ob=[x for x in z if x['route']=='oblique' and x['pair'] is not None];side=[x for x in z if x['route']=='side' and x['row']['catalog_view']=='side' and len(x['paths'])==2]
        result={'category':z[0]['row']['category'],'images':ids,'status':'missing_front_scaffold','anatomical_identity':None,'physical_mm':None,'glb_export_allowed':False,'production_ready':False,'pose_hypotheses':[],'joint':None}
        if len(front)==1:
            f=front[0];sc=scaffold(f['pair']);result['scaffold']={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in sc.items()};result['front_image']=f['row']['image_id'];result['status']='missing_oblique_lens_pair'
            if len(ob)==1:
                o=ob[0];oh=pose_hypotheses(sc,o['pair']/o['w']);result['oblique_image']=o['row']['image_id'];result['pose_hypotheses']=[{**a,'pose':a['pose'].tolist(),'contour_rmse_px':a['contour_rmse']*o['w']} for a in oh];best=min(oh,key=lambda a:a['contour_rmse']);result['status']='missing_two_oriented_paths_in_both_views';poses.append(best['contour_rmse'])
                im=cv2.imread(str(root/o['row']['image']));pred=project(sc['lens_xyz'],best['pose'])*o['w']
                for q in pred:cv2.polylines(im,[np.rint(q).astype('int32')],True,(0,180,255),5,cv2.LINE_AA)
                for q in o['pair']:cv2.polylines(im,[np.rint(q).astype('int32')],True,(255,200,0),3,cv2.LINE_AA)
                cv2.imwrite(str(out/'overlays'/f"{o['row']['image_id']}_lens.jpg"),cv2.resize(im,(900,round(900*o['h']/o['w']))))
                if len(o['paths'])==2 and len(side)==1:
                    s=side[0];result['side_image']=s['row']['image_id'];options=joint_fit(sc,o['pair']/o['w'],oh,o['paths'],s['paths']);d=decision(options);result['joint']=d;result['status']=d['status'];result['all_joint_hypotheses']=options;result['region_order']={'oblique':o['region_ids'],'side':s['region_ids']}
                    if options:
                        best=options[0];q=temples(sc,best['shape']);result['template_prior_xyz']=q.tolist()
                        for a,k in [(o,'oblique'),(s,'side')]:
                            im=cv2.imread(str(root/a['row']['image']));proj=project(q,best[k+'_pose'])*a['w']
                            for p in a['paths']:cv2.polylines(im,[np.rint(p*a['w']).astype('int32')],False,(255,210,0),4,cv2.LINE_AA)
                            for p,col in zip(proj,[(0,180,255),(255,0,180)]):cv2.polylines(im,[np.rint(p).astype('int32')],False,col,5,cv2.LINE_AA)
                            cv2.imwrite(str(out/'overlays'/f"{a['row']['image_id']}_joint.jpg"),cv2.resize(im,(900,round(900*a['h']/a['w']))))
        products[g]=result;print(g,result['status'],flush=True)
    summary={'images_hash_verified':len(views),'products':len(products),'oriented_paths':npaths,'front_scaffolds':sum('scaffold'in p for p in products.values()),'oblique_pose_products':len(poses),'oblique_pose_hypotheses':sum(len(p['pose_hypotheses']) for p in products.values()),'oblique_contour_rmse_fraction_image_width_median':float(np.median(poses)) if poses else None,'joint_attempts':sum(p['joint'] is not None for p in products.values()),'joint_hypotheses':sum(len(p.get('all_joint_hypotheses',[])) for p in products.values()),'status_counts':dict(Counter(p['status'] for p in products.values())),'verified_anatomical_identities':0,'verified_metric_poses':0,'physical_measurements':0,'production_glbs':0,'fresh_benchmark':False,'execution_environment':'colab' if 'google.colab' in sys.modules or 'COLAB_RELEASE_TAG' in os.environ else 'local_cpu','python':platform.python_version(),'v72_results_sha256':sha(root/'v72/results.json'),'pilot_sha256':sha(root/'pilot.csv')}
    dump(out/'products.json',products);dump(out/'summary.json',summary);print(json.dumps(summary,indent=2));return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('out');a=p.parse_args();execute(a.root,a.out)
