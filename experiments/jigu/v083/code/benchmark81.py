from v81 import *
from infer81 import TempleAI
from collections import defaultdict,Counter
import random,time,sys,os
from concurrent.futures import ProcessPoolExecutor
ROOT=None;ASSETS=None;ENGINE=None
def setup(root):
 global ROOT,ASSETS,ENGINE
 ROOT=Path(root);ASSETS=[Asset(p) for p in sorted((ROOT/'templates').glob('*.glb'))];ENGINE=TempleAI(ROOT);import torch;torch.set_num_threads(1);cv2.setNumThreads(1)
def run(job):
 group,rs=job;d=ROOT/'v81_report'/group.replace('/','_');f=d/'report.json'
 if f.exists():return json.loads(f.read_text())
 start=time.monotonic();paths=[r['path'] for r in rs];random.Random(42).shuffle(paths)
 try:r=reconstruct81(paths,ASSETS,d,ENGINE)
 except Exception as e:
  d.mkdir(parents=True,exist_ok=True);r={'status':'rejected','reason':f'{type(e).__name__}: {e}','production_ready':False}
 truth={x['image_id']+'.jpg':x['view_index'] for x in rs};r.update(product_group=group,category=rs[0]['category'],benchmark_set=rs[0]['benchmark_set'],front_correct=truth.get(r.get('front'))=='0',side_correct=truth.get(r.get('side'))=='2',elapsed_s=round(time.monotonic()-start,3));r['AI_observations']={Path(p).name:ENGINE.records.get(Path(p).name) for p in paths};write(f,r);return r

def main():
 root=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve();out=root/'v81_report';out.mkdir(exist_ok=True);groups=defaultdict(list)
 for filename,folder,setname in [('verified.csv','fresh','v8_regression'),('additional.csv','additional','additional_archived')]:
  for r in csv.DictReader((root/filename).open()):
   p=root/folder/(r['image_id']+'.jpg');assert sha(p)==r['sha256'];r.update(path=str(p),benchmark_set=setname);groups[r['product_group']].append(r)
 priority={'164/luspl00883','289/lusmt00474','958/pl8895'};jobs=sorted(groups.items(),key=lambda x:(0 if x[0] in priority else 1 if x[1][0]['benchmark_set']=='additional_archived' else 2,x[0]));results=[]
 if '--pilot-only' in sys.argv:jobs=jobs[:11]
 with ProcessPoolExecutor(max_workers=3,initializer=setup,initargs=(str(root),)) as pool:
  for r in pool.map(run,jobs):
   results.append(r);write(out/'summary.json',{'products':len(results),'statuses':dict(Counter(r['status'] for r in results)),'production_ready':False,'results':results});print(r['product_group'],r['status'],r.get('front'),r.get('side'),r.get('reason',''),r['elapsed_s'],flush=True)
if __name__=='__main__':main()
