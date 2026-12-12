from v8 import *
from collections import defaultdict,Counter
import random,sys,time
root=Path(sys.argv[1] if len(sys.argv)>1 else '.');out=root/'report';out.mkdir(exist_ok=True);rows=list(csv.DictReader((root/'verified.csv').open()));groups=defaultdict(list)
for r in rows:
 p=root/'fresh'/(r['image_id']+'.jpg');assert sha(p)==r['sha256'];groups[r['product_group']].append(r)
assets=[Asset(p) for p in sorted((root/'templates').glob('*.glb'))];results=[]
for group,rs in sorted(groups.items()):
 if (out/group.replace('/','_')/'report.json').exists():
  r=json.loads((out/group.replace('/','_')/'report.json').read_text());results.append(r);continue
 start=time.monotonic();paths=[root/'fresh'/(r['image_id']+'.jpg') for r in rs];random.Random(42).shuffle(paths);d=out/group.replace('/','_');r=reconstruct(paths,assets,d,refine_rims=False);truth={x['image_id']+'.jpg':x['view_index'] for x in rs};r.update(product_group=group,category=rs[0]['category'],front_correct=truth.get(r.get('front'))=='0',side_correct=truth.get(r.get('side'))=='2',elapsed_s=round(time.monotonic()-start,3));write(d/'report.json',r);results.append(r);print(group,r['status'],r.get('front'),r.get('side'),r.get('reason',''),r['elapsed_s'],flush=True)
write(out/'summary.json',{'products':len(results),'images':len(rows),'statuses':dict(Counter(r['status'] for r in results)),'front_correct':sum(r['front_correct'] for r in results),'side_correct':sum(r['side_correct'] for r in results),'both_correct':sum(r['front_correct'] and r['side_correct'] for r in results),'exports_both_correct':sum(r['status']=='diagnostic_export' and r['front_correct'] and r['side_correct'] for r in results),'production_ready':False,'results':results})
