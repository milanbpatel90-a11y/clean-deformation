from v83 import *
from benchmark82 import CachedAI
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import random,sys,time
ROOT=ASSETS=AI=None
def setup(root):
 global ROOT,ASSETS,AI
 ROOT=Path(root);ASSETS=[Asset(p) for p in sorted((ROOT/'templates').glob('*.glb'))];AI=CachedAI(ROOT);cv2.setNumThreads(1);import torch;torch.set_num_threads(1)
def run(job):
 group,rs=job;d=ROOT/'v83_report'/group.replace('/','_');d.mkdir(parents=True,exist_ok=True);t=time.monotonic();paths=[r['path'] for r in rs];random.Random(42).shuffle(paths);truth={Path(r['path']).name:r['view_index'] for r in rs};guide={v:k for k,v in truth.items()}
 def trial(folder,**kw):
  try:return reconstruct83(paths,ASSETS,d/folder,AI,rank_policy='experimental',**kw)
  except Exception as e:return {'status':'rejected','reason':f'{type(e).__name__}: {e}'}
 auto=trial('automatic');r=auto;mode='automatic';correct=lambda x:x.get('status')=='diagnostic_export' and truth.get(x.get('front'))=='0' and truth.get(x.get('side'))=='2'
 if group in {'173/luspl00930','214/luspl00885'} and not correct(auto):r=trial('guided',declared_front=guide['0'],declared_side=guide['2']);mode='catalog-confirmed view simulation'
 rr={'product_group':group,'category':rs[0]['category'],'set':rs[0]['set'],'auto_correct':correct(auto),'selected_correct':correct(r),'mode':mode,'status':r.get('status'),'reason':r.get('reason'),'front':r.get('front'),'side':r.get('side'),'template':r.get('selected_template'),'structure':r.get('structure_evidence'),'seconds':round(time.monotonic()-t,2),'production_ready':False,'AI_observations':AI.records.copy()};AI.records.clear()
 if r.get('status')=='diagnostic_export':
  p=d/('automatic' if mode=='automatic' else 'guided')/'diagnostic.glb';sc=trimesh.load(p,force='scene');rr.update(file=str(p.relative_to(ROOT)),sha256=sha(p),watertight=all(g.is_watertight and g.is_winding_consistent for g in sc.geometry.values()),components=len(sc.geometry),vertices=sum(len(g.vertices) for g in sc.geometry.values()),triangles=sum(len(g.faces) for g in sc.geometry.values()))
 write(d/'result.json',rr);print(group,rr['status'],rr['selected_correct'],mode,rr['template'],rr['reason'],flush=True);return rr
def main():
 root=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve();groups=defaultdict(list)
 for fn,folder,setname in [('novel.csv','novel','historical_rejections'),('fresh83.csv','fresh83','new_archived')]:
  for r in csv.DictReader((root/fn).open()):
   if setname=='historical_rejections' and r['product_group'] not in {'173/luspl00930','214/luspl00885'}:continue
   p=root/folder/(r['image_id']+'.jpg');assert sha(p)==r['sha256'];r.update(path=str(p),set=setname);groups[r['product_group']].append(r)
 jobs=list(groups.items());jobs=jobs[:2] if '--rejections-only' in sys.argv else jobs
 with ProcessPoolExecutor(max_workers=3,initializer=setup,initargs=(str(root),)) as pool:res=list(pool.map(run,jobs))
 write(root/'v83_report/summary.json',{'results':res,'production_ready':False})
if __name__=='__main__':main()
