import csv,json,numpy as np
from pathlib import Path
rows=list(csv.DictReader(open('v4/index.csv')))
def arrays(split):
 d=dict(np.load('/tmp/'+split+'.npz'))
 d['sun']=np.array([rows[i]['category']=='sunglasses' for i in d['ids']])
 return d
def score(d,key,thresholds,mode=None):
 q=d['sun'] if mode=='sun' else ~d['sun'] if mode=='eye' else slice(None)
 y=d['y'][q];l,s,m=d[key][q].transpose(1,0,2,3)
 z=np.where(m>np.where(s==8,thresholds[0],thresholds[1]),s,l)
 valid=y<10
 cm=np.bincount(y[valid].astype(int)*10+z[valid].astype(int),minlength=100).reshape(10,10)
 iou=cm.diagonal()/(cm.sum(0)+cm.sum(1)-cm.diagonal()).clip(1)
 return [len(y),*iou[8:].tolist(),float(iou[1:].mean())]
def tune(d,key):
 l,s,m=d[key].transpose(1,0,2,3); y=d['y']
 out=[]
 for side in [8,9]:
    keep=(s==side)&(y<10)&(m>-5)
    a=m[keep];b=y[keep]==side;pos=(y==side).sum()
    out.append(float(max(np.arange(-5,5.01,.25),key=lambda t:((b&(a>t)).sum()/(pos+(~b&(a>t)).sum()),-abs(t)))))
 return out
v=arrays('val')
candidates=[(k,t) for k in ('raw','flip') for t in ([0,0],tune(v,k))]
for k,t in candidates:print(k,t,score(v,k,t))
k,t=max(candidates,key=lambda a:sum(score(v,*a)[1:3]))
cfg=dict(method=k,thresholds=t)
Path('release/config.json').write_text(json.dumps(cfg))
res={}
for split,d in [('val',v),('test',arrays('test'))]:
 for mode in ('all','eye','sun'):
    res[split+'_'+mode]=dict(baseline=score(d,'raw',[0,0],mode),candidate=score(d,k,t,mode))
print(res)
Path('release/benchmark.json').write_text(json.dumps(res,indent=2))
