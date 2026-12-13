from core import *
import json
rng=np.random.default_rng(12);c.setRNGSeed(12)
def get(r):
 f=r['id']+'.png';v=int(r['view'])
 return c.imread(str(root/'crops'/f)),c.imread(str(root/'labels'/f),0),v
X=[];Y=[]
for r in rows:
 if r['split']!='train':continue
 im,m,v=get(r)
 if (m==255).all():continue
 y=m[1::2,1::2].ravel()
 pos=np.flatnonzero((y>0)&(y<255));neg=np.flatnonzero(y==0)
 ix=np.r_[rng.choice(pos,min(len(pos),60),False),rng.choice(neg,140,False)]
 X.append(features(im,v)[ix]);Y.append((y[ix]>0).astype(np.int32))
net=c.ml.RTrees_create();net.setMaxDepth(15);net.setMinSampleCount(6);net.setActiveVarCount(8);net.setTermCriteria((c.TERM_CRITERIA_MAX_ITER,64,0))
net.train(np.vstack(X),c.ml.ROW_SAMPLE,np.concatenate(Y));net.save(str(root/'pads.xml.gz'))
net=c.ml.RTrees_load(str(root/'pads.xml.gz'))
print(len(X),'training',flush=True)
def stats(sub,t):
 I=A=B=tp=fp=tn=fn=0
 for r,p,m,v in sub:
  z=decode(p,t,v)
  a=(m>0)&(m!=255);b=(z>0)&(m!=255)
  I+=int((a&b).sum());A+=int(a.sum());B+=int(b.sum())
  if a.any():
   if b.any():tp+=1
   else:fn+=1
  elif b.any():fp+=1
  else:tn+=1
 return dict(n=len(sub),iou=I/max(A+B-I,1),TP=tp,FP=fp,FN=fn,TN=tn)
metrics={};report=[]
for split in ['val','test','train']:
 sub=[]
 for r in rows:
  if r['split']!=split:continue
  im,m,v=get(r);p=predict(net,im,v)
  sub.append((r,p,m,v))
 if split=='val':
  ts={v:max(np.arange(.2,.9,.05),key=lambda t:stats([s for s in sub if s[3]==v and (s[2]!=255).any()],t)['iou']) for v in (1,2,3)}
  metrics['thresholds']=ts
 metrics[split]={v:stats([s for s in sub if s[3]==v and (s[2]!=255).any()],ts[v]) for v in ts}
 print(split,metrics[split],flush=True)
 for r,p,m,v in sub:
  z=decode(p,ts[v],v);k=r['id']
  c.imwrite(str(root/'predictions'/(k+'.png')),z)
  report.append([k,r['product'],split,r['category'],v,r['flags'],r['source_status'],int(((m>0)&(m!=255)).sum()),int((z>0).sum()),'HOLD' if (m==255).all() else 'DISAGREE' if bool(z.any())!=bool(((m>0)&(m!=255)).any()) else 'REVIEW'])
(root/'metrics.json').write_text(json.dumps(metrics,indent=2))
with open(root/'queue.csv','w') as f:
 w=csv.writer(f);w.writerow('id product split category view prior_flags source_status draft_pixels predicted_pixels status'.split());w.writerows(report)
