from core import *
import sys,json
reviews=json.loads(Path(sys.argv[1]).read_text())
for v in range(1,4):
 n=a=b=i=0
 for r in rows:
  k=r['id'];h=reviews.get(k)
  if int(r['view'])!=v or not h or r['split']!='test' or h['assisted'] or h['decision'] not in ('outline','negative'):continue
  assert (h['width'],h['height'])==(200,160)
  gt=np.array(h['pixels']).reshape(160,200)>0 if h['decision']=='outline' else np.zeros((160,200),bool)
  pred=c.imread(str(root/'predictions'/(k+'.png')),0)>0
  a+=int(gt.sum());b+=int(pred.sum());i+=int((gt&pred).sum());n+=1
 print('View',v,'unassisted test records',n,'binary IoU',i/(a+b-i) if a+b else 'undefined')
