"""Replay V7 report using unchanged teachers and V6.3 checkpoint. No training."""
from pathlib import Path
import argparse,json
import cv2,numpy as np,torch
from PIL import Image
import engine71 as e
import pipeline as p
from engine import dump,sha,route
from boundary63 import metrics
import model62

def evaluate(root,old,out,device='cpu'):
    root,old,out=map(Path,(root,old,out));out.mkdir(parents=True,exist_ok=False);rows=p.verify(root);oldrows={r['image_id']:r for r in json.loads((old/'results.json').read_text())};m,s,w=p.setup(root,device);results=[];mets=[]
    assert len(rows)==len(oldrows)==72
    for r in rows:
        i=r['image_id'];prev=oldrows[i];assert prev['image_sha256']==r['image_sha256'];im=Image.open(root/r['image']).convert('RGB');rgb=np.asarray(im);shape=rgb.shape[:2];ri=route(rgb,w);assert ri['view']==prev['route']['view'];ms=[]
        for k in p.KINDS:
            f=root/'teachers'/i/f'gd_{k}.png';f=f if f.exists() else old/'fresh_teachers'/i/f'gd_{k}.png';assert sha(f)==prev['teacher_hashes'][k],(i,k);ms.append(p.mask_load(f,shape))
        frames,lenses,legs=ms;student=np.zeros(shape,bool);v7=None; source='not_required'
        f=old/'images'/i/'temple_visible_union.png'
        if f.exists():
            assert sha(f)==prev['mask_files']['temple_visible_union']['sha256'];v7=p.mask_load(f,shape)
        if ri['view']=='side':
            f=old/'images'/i/'v63_refined.png'
            if f.exists():student=p.mask_load(f,shape);source='replayed_v7_v63_export'
            else:student=model62.refine(model62.probability(m,s,im,device),rgb);source='fresh_v63_inference'
        masks,geo,flags,diag=e.infer(rgb,ri,*ms,student,v7);diag['student_provenance']=source
        od=out/'images'/i;od.mkdir(parents=True);files={}
        for k,a in masks.items():
            f=od/(k+'.png');Image.fromarray(a.astype('uint8')*255).save(f);files[k]={'file':f.name,'sha256':sha(f),'pixels':int(a.sum())}
        rec={**{k:r[k] for k in ['image_id','image_sha256','product_group','category','catalog_view','split']},'route':ri,'geometry':geo,'flags':flags,'adaptive':diag,'teacher_hashes':prev['teacher_hashes'],'mask_files':files,'status':'candidate_only_not_production'}
        pic=p.overlay(rgb,masks,geo);pic.thumbnail((900,450));pic.save(od/'overlay.jpg',quality=90);dump(od/'result.json',rec);results.append(rec)
        if r['reference'] and r['catalog_view'] in ('side','oblique'):
            g=p.mask_load(root/r['reference'],shape);preds={'v71':masks.get('temple_visible_union'),'v71_geometry_support':masks.get('geometry_support_only')}
            for k in ['v63_refined','v7_routed_candidate','glasses_detector_legs']:
                f=old/'images'/i/(k+'.png');preds[k]=p.mask_load(f,shape) if f.exists() else None
            for name,a in preds.items():
                accepted=a is not None and a.any();a=a if accepted else np.zeros(shape,bool);mets.append({'image_id':i,'model':name,'category':r['category'],'catalog_view':r['catalog_view'],'accepted':bool(accepted),**metrics(a,g)})
        print(i,ri['view'],diag.get('selected_source'),len([k for k in geo if k.startswith('temple_region_')]),flags[:3],flush=True)
    groups={g:e.product([r for r in results if r['product_group']==g]) for g in sorted({r['product_group'] for r in results})};dump(out/'results.json',results);dump(out/'product_geometry.json',groups);dump(out/'retrospective_metrics.json',mets)
    matched={x['image_id'] for x in mets if x['model']=='v7_routed_candidate' and x['accepted']} & {x['image_id'] for x in mets if x['model']=='v71' and x['accepted']};agg={}
    for subset,ids in [('fixed_20',{x['image_id'] for x in mets}),('matched',matched)]:
        agg[subset]={}
        for name in sorted({x['model'] for x in mets}):
            agg[subset][name]={}
            for view in ['all','side','oblique']:
                z=[x for x in mets if x['model']==name and x['image_id'] in ids and (view=='all' or x['catalog_view']==view)];
                if z:agg[subset][name][view]={'n':len(z),'coverage':sum(x['accepted'] for x in z),'mean_iou':float(np.mean([x['iou'] for x in z])),'mean_boundary_f1':float(np.mean([x['boundary_f1'] for x in z]))}
    summary={'images':len(results),'geometry':{},'benchmark':agg,'fresh_accuracy':None,'production_ready':False,'product_groups':len(groups),'products_with_two_side_paths':sum(x['side_two_path_candidates'] for x in groups.values()),'products_with_view_coverage_and_2d_evidence':sum(x['status']=='candidate_2d_evidence_only' for x in groups.values()),'view_conflicts':sum('side_like_geometry_conflicts_with_route_review' in x['flags'] for x in results),'retrospective_only':True}
    for view in ['side','oblique']:
        z=[x for x in results if x['route']['view']==view];counts=[sum(k.startswith('temple_region_') for k in x['geometry']) for x in z];oldcounts=[sum(k.startswith('temple_region_') for k in oldrows[x['image_id']]['geometry']) for x in z];summary['geometry'][view]={'images':len(z),'v7_path_images':sum(n>0 for n in oldcounts),'v71_path_images':sum(n>0 for n in counts),'v7_two_path_images':sum(n==2 for n in oldcounts),'v71_two_path_images':sum(n==2 for n in counts),'v7_paths':sum(oldcounts),'v71_paths':sum(counts)}
    dump(out/'summary.json',summary);print(json.dumps(summary,indent=2));return summary
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root');a.add_argument('previous_report');a.add_argument('output');a.add_argument('--device',default='cpu');v=a.parse_args();torch.set_num_threads(4);cv2.setNumThreads(2);evaluate(v.root,v.previous_report,v.output,v.device)
