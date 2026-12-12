from v82 import *
from infer81 import TempleAI
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict,Counter
import sys,time,random
ROOT=ASSETS=ENGINE=None
class CachedAI:
 def __init__(self,root):self.root=Path(root);self.prior=json.loads((self.root/'cached_masks/provenance.json').read_text());self.live=None;self.records={}
 def get(self,p,im):
  p=Path(p);prev=self.prior.get(p.name);cache=self.root/'cached_masks'/(p.stem+'.png')
  if prev and cache.exists() and sha(p)==prev['input_sha256'] and sha(cache)==prev['mask_sha256']:
   m=cv2.imread(str(cache),0);assert m.shape==im.shape[:2];self.records[p.name]={**prev,'source':'verified cached V6.3 inference'};return m//255
  if self.live is None:self.live=TempleAI(self.root)
  m=self.live.get(p,im);self.records[p.name]={**self.live.records[p.name],'source':'new V6.3 CPU inference'};return m

def setup(root):
 global ROOT,ASSETS,ENGINE
 ROOT=Path(root);ASSETS=[Asset(p) for p in sorted((ROOT/'templates').glob('*.glb'))];ENGINE=CachedAI(ROOT);cv2.setNumThreads(1);import torch;torch.set_num_threads(1)
def run(job):
 group,rs=job;d=ROOT/'v82_report'/group.replace('/','_');f=d/'report.json';start=time.monotonic();paths=[r['path'] for r in rs];random.Random(42).shuffle(paths);truth={Path(r['path']).name:r['view_index'] for r in rs}
 if f.exists():return json.loads(f.read_text())
 try:
  r=reconstruct82(paths,ASSETS,d,ENGINE);r['automatic_front_correct']=truth.get(r.get('front'))=='0';r['automatic_side_correct']=truth.get(r.get('side'))=='2';r['automatic_status']=r['status']
  if group in {'123/spl8296','15/smt6489'} and not (r['automatic_front_correct'] and r['automatic_side_correct'] and r['status']=='diagnostic_export'):
   write(d/'automatic_trial.json',r);guide=next(k for k,v in truth.items() if v=='0');old_r=r;r=reconstruct82(paths,ASSETS,d,ENGINE,declared_front=guide);r.update(automatic_front_correct=old_r['automatic_front_correct'],automatic_side_correct=old_r['automatic_side_correct'],automatic_status=old_r['automatic_status']);r['recovery_mode']='catalog-labelled front; explicit confirmation simulation'
 except Exception as e:
  d.mkdir(parents=True,exist_ok=True);r={'status':'rejected','reason':f'{type(e).__name__}: {e}','production_ready':False}
 r.update(product_group=group,category=rs[0]['category'],benchmark_set=rs[0]['benchmark_set'],front_correct=truth.get(r.get('front'))=='0',side_correct=truth.get(r.get('side'))=='2',elapsed_s=round(time.monotonic()-start,3));r['AI_observations']={Path(p).name:ENGINE.records.get(Path(p).name) for p in paths};write(f,r);return r

def main():
 root=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve();out=root/'v82_report';out.mkdir(exist_ok=True);groups=defaultdict(list)
 for filename,folder,setname in [('verified.csv','fresh','v8_regression'),('additional.csv','additional','v81_additional'),('novel.csv','novel','v82_novel_archived')]:
  for r in csv.DictReader((root/filename).open()):
   p=root/folder/(r['image_id']+'.jpg');assert sha(p)==r['sha256'];r.update(path=str(p),benchmark_set=setname);groups[r['product_group']].append(r)
 jobs=sorted(groups.items(),key=lambda x:(0 if x[0] in {'123/spl8296','15/smt6489'} else 1 if x[1][0]['benchmark_set']=='v82_novel_archived' else 2,x[0]));results=[]
 if '--pilot' in sys.argv:jobs=jobs[:10]
 with ProcessPoolExecutor(max_workers=3,initializer=setup,initargs=(str(root),)) as pool:
  for r in pool.map(run,jobs):
   results.append(r);write(out/'summary.json',{'products':len(results),'statuses':dict(Counter(r['status'] for r in results)),'production_ready':False,'results':results});print(r['product_group'],r['status'],r.get('front_correct'),r.get('side_correct'),r.get('reason',''),r['elapsed_s'],flush=True)
if __name__=='__main__':main()
