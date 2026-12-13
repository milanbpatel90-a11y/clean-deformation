from fix import *
import shutil,zipfile,json
from collections import Counter
D=R/'labels';D.mkdir(exist_ok=True)
L={r['id']:r for r in csv.DictReader(open(R/'corrections.csv'))}
assert Counter(x['previous_status'] for x in L.values())=={'HOLD':9,'DISAGREE':93}
with open(R/'queue_v7.csv','w') as f:
 w=csv.writer(f);w.writerow(list(Q[0])+['decision_v7','review_status','new_area','mask_sha256'])
 for r in Q:
  k=r['id'];fn=k+'.png'
  assert (r['status']!='REVIEW')==(k in L)
  p=(R/'fixed' if k in L else V/'labels')/fn;shutil.copyfile(p,D/fn)
  m=c.imread(str(D/fn),0);assert m.shape==(160,200) and np.isin(m,[0,1,10,11,255]).all()
  assert not (m==255).all()
  w.writerow([*r.values(),L.get(k,{}).get('decision','unchanged'),('QUARANTINE' if k=='real_000563' else 'HUMAN_REVIEW_PENDING'),int(((m>0)&(m!=255)).sum()),hashlib.sha256(p.read_bytes()).hexdigest()])
for folder,n in [('sunglasses',200),('fixed',102),('labels',750),('candidate',21),('reference',21)]:
 assert len(list((R/folder).glob('*.png')))==n
assert (R.parent/'Jigu-V7-Review.html').read_text().count('<article ')==123
with zipfile.ZipFile(R.parent/'Jigu-V7.zip','w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 for d in [R,V]:
  for p in d.rglob('*'):
   if p.is_file() and '__pycache__' not in p.parts and (d==R or p.parent.name in ['crops','labels','predictions'] or p.name in ['queue.csv','index.csv']):z.write(p,str(p.relative_to(R.parent)))
with zipfile.ZipFile(R.parent/'Jigu-V7.zip') as z:assert z.testzip() is None
print('Checks passed')
