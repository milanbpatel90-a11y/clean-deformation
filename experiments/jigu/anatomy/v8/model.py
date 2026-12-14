from prep import *
import torch,sys,json
from torch import nn
torch.set_num_threads(2);c.setNumThreads(1)
def features(im):
 # Rotate feature offsets toward the bridge, sharing parameters across sides.
 g=c.cvtColor(im,c.COLOR_BGR2GRAY).astype(np.float32)/255
 sat=np.zeros_like(g)
 edge=np.hypot(c.Sobel(g,-1,1,0),c.Sobel(g,-1,0,1))
 y,x=np.indices(g.shape,dtype='float32')
 x=np.abs(x-199.5)/200
 f=[x,y/320,g,sat,edge,np.abs(c.Laplacian(g,-1))]
 for k in [5,15,39,79]:
  a=c.blur(g,(k,k))
  f.extend([a,np.sqrt(np.maximum(0,c.blur(g*g,(k,k))-a*a)),c.blur(edge,(k,k)),c.blur(sat,(k,k)),c.blur(np.float32(g>.95),(k,k)),c.blur(np.float32(g<.4),(k,k))])
 for d in [5,16,35]:
  for sign in [-1,1]:
   f.extend([np.where(np.arange(400)<200,np.roll(g,d*sign,1),np.roll(g,-d*sign,1)),np.roll(g,d*sign,0)])
 for a in [g,edge,sat]:
  f.append(c.blur(a,(21,21))[:,::-1])
 for thr in [.25,.55,.85,.95]:
  z=(g<thr).astype(np.float32)
  f.append(np.minimum(1,np.hstack([np.cumsum(z[:,199::-1],1)[:,::-1],np.cumsum(z[:,200:],1)])/24))
 return np.stack(f,axis=2)
def network(n):
 return nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,1))
def clean(p,t):
 a=c.GaussianBlur(p,(7,7),1.5)
 n,l,stats,_=c.connectedComponentsWithStats(np.uint8(a>t))
 ok=stats[:,4]>=130;ok[0]=False
 # Exclude the central bridge. Frame geometry is fixed by the catalog pose.
 out=np.uint8(ok[l]);out[:,168:232]=0
 return out
def fit(X,Y,device,seed):
 torch.manual_seed(seed)
 x=torch.tensor(np.vstack(X),device=device);y=torch.tensor(np.concatenate(Y),device=device,dtype=torch.float32)
 mu=x.mean(0);sd=x.std(0).clamp_min(.03)
 x=(x-mu)/sd
 net=network(x.shape[1]).to(device)
 opt=torch.optim.AdamW(net.parameters(),lr=.004)
 for epoch in range(32):
  if epoch==24:opt.param_groups[0]['lr']=.001
  for ix in torch.randperm(len(x),device=device).split(1024):
   l=nn.functional.binary_cross_entropy_with_logits(net(x[ix]+torch.randn_like(x[ix])*.08)[:,0],y[ix])
   opt.zero_grad();l.backward();opt.step()
 return dict(mean=mu.cpu(),sd=sd.cpu(),weights=net.cpu().state_dict())
@torch.inference_mode()
def infer(models,im):
 x=torch.from_numpy(features(im));p=[]
 for m in models:
  net=network(x.shape[2]);net.load_state_dict(m['weights'])
  p.append(net((x-m['mean'])/m['sd']).sigmoid().numpy()[:,:,0])
 return np.mean(p,axis=0)
def read(k,folder='rgb'):
 return c.imread(str(root/folder/(k+'.png')),1 if folder=='rgb' else 0)
def stats(records,t):
 I=U=tp=fp=tn=fn=0
 for p,y in records:
  z=(clean(p,t)>0)&(y!=255);a=y==1
  I+=int((a&z).sum());U+=int((a|z).sum())
  if a.any():
   if z.any():tp+=1
   else:fn+=1
  elif z.any():fp+=1
  else:tn+=1
 return dict(n=len(records),intersection=I,union=U,iou=I/max(U,1),TP=tp,FP=fp,FN=fn,TN=tn)
def train(device):
 rng=np.random.default_rng(31)
 train=[r['id'] for r in rows if r['split']=='train']
 X=[];Y=[];folds=[];counts=[0,0]
 for k in train:
  y=read(k,'labels');f=features(read(k)).reshape(128000,-1)
  assert y.shape==(320,400) and np.isin(y,[0,1,255]).all()
  pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
  j=int(len(pos)>0);folds.append(counts[j]%4);counts[j]+=1
  ix=np.r_[rng.choice(pos,min(len(pos),420),False),rng.choice(neg,850,False)]
  X.append(f[ix]);Y.append(y.ravel()[ix])
 print(device,counts,flush=True)
 held={}
 for i in range(4):
  m=fit([a for j,a in enumerate(X) if folds[j]!=i],[a for j,a in enumerate(Y) if folds[j]!=i],device,50+i)
  for k,j in zip(train,folds):
   if i==j:held[k]=(infer([m],read(k)),read(k,'labels'))
  print(i,stats(list(held.values()),.5),flush=True)
 grid=[(stats(list(held.values()),t)['iou'],t) for t in [.3,.4,.5,.6,.7,.8,.85,.9]]
 t=max(grid)[1]
 print(grid,flush=True)
 models=[fit(X,Y,device,82+j) for j in range(3)]
 torch.save(dict(models=models,threshold=t),root/'folded.pt')
 out=root/'outputs';out.mkdir(exist_ok=True)
 for r in rows:
  k=r['id'];p=held[k][0] if k in held else infer(models,read(k))
  c.imwrite(str(out/(k+'.png')),clean(p,t))
 (root/'run.json').write_text(json.dumps(dict(device=device,threshold=t,folds=dict(zip(train,folds)),grid=grid),indent=2))
if __name__=='__main__':train(sys.argv[1])
