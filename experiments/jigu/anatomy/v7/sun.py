from fix import *
from sklearn.ensemble import ExtraTreesClassifier
import joblib
c.setNumThreads(1)
def features(im,v):
 g=c.cvtColor(im,c.COLOR_BGR2GRAY).astype('float32')
 y,x=np.indices(g.shape,np.float32)
 edge=np.hypot(c.Sobel(g,-1,1,0),c.Sobel(g,-1,0,1))
 f=[g,x,y,im.max(2)-im.min(2),x*0+v,edge]
 for n in (5,15,31,61):
  u=c.blur(g,(n,n))
  f.extend([u,c.blur(g*g,(n,n))-u*u,c.blur(edge,(n,n)),c.blur((g>242).astype('float32'),(n,n)),c.blur((g<80).astype('float32'),(n,n)),c.blur((edge>130).astype('float32'),(n,n))])
 for d in (7,19):
  for j in [-1,1]:
   for ax in [0,1]:f.append(np.roll(g,d*j,ax))
 return np.stack(f,2).astype('float32')
def roi(im,v):
 h,w=im.shape[:2];x=[0,60,12,150][v]
 return c.resize(im[round(.3*h):round(.7*h),round(w*x/400):round(w*(x+100)/400)],(200,160),interpolation=c.INTER_AREA)
def both(im,v):return np.stack([im,im[:,::-1]],0) if v==3 else [im]
def product(ims):
 f=[]
 for v,im in enumerate(ims,1):
  g=c.cvtColor(im,c.COLOR_BGR2GRAY).astype('float32')
  t=np.abs(c.Laplacian(g,-1));a=c.absdiff(g,c.GaussianBlur(g,(9,9),2))
  for u in (g,t,a):
   for z in (u,u[35:130,40:160]):
    f.extend(np.percentile(z,[5,25,50,75,90,95,98,99.5]));f.extend([z.mean(),z.std()])
  for n in (7,23):
   for z in (a,t):
    b=c.blur(z,(n,n));f.extend(np.percentile(b,[70,85,95,99,100]))
 return np.array(f)
def target(i):
 f=R/'fixed'/name(i)
 if f.exists():return c.imread(str(f),0)
 return read('labels',i)
def train():
 marks={i:a for i,*a in (list(map(int,l.split())) for l in (R/'trainmarks.txt').read_text().splitlines())}
 rng=np.random.default_rng(25);X=[];Y=[];W=[];F=[];T=[]
 for row in Q:
  if row['split']!='train' or row['source_status'].startswith('REJECT') or row['id']=='real_000563':continue
  i=int(row['id'][-6:]);v=int(row['view']);im=read('crops',i);m=target(i)
  if v==1:
   F.append(product([read('crops',i+j) for j in range(3)]));T.append(int(any(np.isin(target(i+j),[1,10,11]).any() for j in range(3))))
  if i in marks:
   m=np.zeros_like(m)
   for x,y,a,b,th in np.reshape(marks[i],(-1,5)):
    c.ellipse(m,(round(x*1.25),round(y*1.25)),(round(a*1.25),round(b*1.25)),th,0,360,1,-1)
   m[c.cvtColor(im,c.COLOR_BGR2GRAY)>=245]=0
  if (m==255).all():continue
  for z,lab in zip(both(im,v),both(m,v)):
   ix=np.flatnonzero((lab>0)&(lab<255));neg=np.flatnonzero(lab==0)
   pick=np.r_[rng.choice(ix,min(len(ix),75),False),rng.choice(neg,120,False)]
   X.append(features(z,v).reshape(32000,-1)[pick]);Y.extend(lab.ravel()[pick]>0);W.extend([4 if row['category']=='sunglasses' else 1]*len(pick))
 gate=ExtraTreesClassifier(n_estimators=250,min_samples_leaf=2,random_state=31).fit(F,T)
 net=ExtraTreesClassifier(n_estimators=64,max_depth=19,min_samples_leaf=5,n_jobs=4,random_state=30).fit(np.vstack(X),Y,sample_weight=W)
 joblib.dump((gate,net),R/'sun.joblib',compress=2)
if __name__=='__main__':train()
