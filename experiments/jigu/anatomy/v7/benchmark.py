from predict import *
models=joblib.load(R/'sun.joblib')
def group(s):return [int(r['id'][-6:]) for r in Q if r['view']=='1' and r['split']==s and (s=='val' or r['category']=='sunglasses')]
def ims(i):return [read('crops',i+j) for j in range(3)]
def calc(p,t):
 a=(p>0)&(t!=255);b=(t>0)&(t!=255)
 return np.array([int((a&b).sum()),int((a|b).sum()),int(a.any() and b.any()),int(a.any() and not b.any()),int(b.any() and not a.any())])
def score(x):
 i,u,tp,fp,fn=map(int,np.sum(x,axis=0))
 return dict(iou=i/max(u,1),intersection=i,union=u,TP=tp,FP=fp,FN=fn)
def choose():
 val={i:infer(models,ims(i)) for i in group('val')}
 print('validation',[(i,round(g,2)) for i,(g,p) in val.items() if g>.25],flush=True)
 gate=.35
 cuts=[]
 for j in range(3):
  refs={i:target(i+j) for i in val}
  def objective(t):
   return score([calc(mask(p[j] if g>=gate else p[j]*0,t,j+1),refs[i]) for i,(g,p) in val.items()])['iou']
  opts=[(objective(t),t) for t in [.12,.18,.24,.30,.36,.42,.48,.54,.60,.66]]
  print(j,opts,flush=True);cuts.append(max(opts)[1])
 cfg=dict(gate=gate,thresholds=cuts);(R/'settings.json').write_text(json.dumps(cfg));return cfg
if __name__=='__main__':
 cfg=choose()
 if '--eval' not in sys.argv:sys.exit()
 scores={};(R/'candidate').mkdir(exist_ok=True);(R/'baseline').mkdir(exist_ok=True)
 for i in group('test'):
  g,outputs=run(models,ims(i),cfg);print(i,round(g,3),[int((a>0).sum()) for a in outputs])
  for j,z in enumerate(outputs):
   k=i+j;old=read('predictions',k)
   c.imwrite(str(R/'baseline'/name(k)),old);c.imwrite(str(R/'candidate'/name(k)),z)
   for tag,ref in [('original',read('labels',k)),('independent',c.imread(str(R/'reference'/name(k)),0))]:
    for model,a in [('v6',old),('v7',z)]:
     for view in (str(j+1),'pooled'):
      scores.setdefault('_'.join([tag,model,view]),[]).append(calc(a,ref))
 stats={k:score(x) for k,x in scores.items()}
 print({k:round(s['iou'],4) for k,s in stats.items()});(R/'metrics.json').write_text(json.dumps(stats,indent=2))
