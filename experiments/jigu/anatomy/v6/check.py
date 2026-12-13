from core import *
import json
from collections import Counter
q=list(csv.DictReader(open(root/'queue.csv')))
assert len(q)==len(set(r['id'] for r in q))==750
assert all(len({r['split'] for r in q if r['product']==k})==1 for k in set(r['product'] for r in q))
counts={}
for r in q:
 k=r['id'];v=int(r['view'])
 m=c.imread(str(root/'labels'/(k+'.png')),0);p=c.imread(str(root/'predictions'/(k+'.png')),0)
 assert m.shape==p.shape==(160,200)
 assert set(np.unique(p))<={0,1} if v==2 else set(np.unique(p))<={0,10,11}
 if r['split']=='test' and r['status']!='HOLD':
  a=(m>0)&(m<255);b=(p>0)&(m<255)
  for name in [str(v),r['category']+'_'+str(v)]:
   rec=counts.setdefault(name,Counter())
   rec.update(n=1,intersection=int((a&b).sum()),union=int((a|b).sum()))
for name,r in counts.items():
 r['iou']=r['intersection']/max(1,r['union'])
 if name.isdigit():assert r['iou']==json.loads((root/'metrics.json').read_text())['test'][name]['iou']
print(counts)
(root/'groups.json').write_text(json.dumps(counts,indent=2))
