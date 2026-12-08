from v8 import *
from concurrent.futures import ProcessPoolExecutor
import sys,time,random
ROOT=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve(); old=ROOT/'report';new=ROOT/'refined';new.mkdir(exist_ok=True)
def worker(d):
 r=json.loads(d.read_text());g=r['product_group'];out=new/g.replace('/','_');p=out/'report.json'
 if p.exists():return json.loads(p.read_text())
 start=time.monotonic(); paths=[ROOT/'fresh'/i['name'] for i in r['inputs']];assets=[Asset(p) for p in sorted((ROOT/'templates').glob('*.glb'))];x=reconstruct(paths,assets,out);truth={i['name']:i for i in r['inputs']};x.update(product_group=g,category=r['category'],front_correct=x.get('front')==r.get('front') and r['front_correct'],side_correct=x.get('side')==r.get('side') and r['side_correct'],elapsed_s=round(time.monotonic()-start,3));write(p,x);return x
if __name__=='__main__':
 jobs=[d for d in old.glob('*/report.json') if json.loads(d.read_text())['status']=='diagnostic_export']
 with ProcessPoolExecutor(max_workers=4) as e:
  results=list(e.map(worker,sorted(jobs)))
 for x in results:print(x['product_group'],x['status'],flush=True)
 write(new/'summary.json',{'results':results})
