from sun import *
import sys,json
def infer(models,ims):
 gate,net=models
 prob=gate.predict_proba([product(ims)])[0,1]
 ps=[]
 for v,im in enumerate(ims,1):
  probs=[]
  for z in both(im,v):
   p=net.predict_proba(features(z,v)[::2,::2].reshape(8000,-1))[:,1].reshape(80,100)
   probs.append(p if not probs else p[:,::-1])
  p=c.resize(c.GaussianBlur(np.mean(probs,axis=0),(3,3),.8),(200,160))
  gray=c.cvtColor(im,c.COLOR_BGR2GRAY)
  p[(gray>=245)|(gray<35)]=0
  ps.append(p)
 return prob,ps
def mask(p,t,v):
 n,l,s,_=c.connectedComponentsWithStats(np.uint8(p>=t))
 a=np.zeros_like(l,np.uint8)
 for j in range(1,n):
  if s[j,4]>=35:a[l==j]=1 if v==2 else 11
 if v==3:a[:,100:][a[:,100:]>0]=10
 return a
def run(models,ims,config):
 g,ps=infer(models,ims)
 return g,[mask(p if g>=config['gate'] else p*0,config['thresholds'][v-1],v) for v,p in enumerate(ps,1)]
if __name__=='__main__':
 if len(sys.argv)!=5:sys.exit('python predict.py angled.jpg side.jpg folded.jpg new_output_dir')
 imgs=[c.imread(p) for p in sys.argv[1:4]]
 if any(im is None or abs(im.shape[1]/im.shape[0]-2)>.05 for im in imgs):raise ValueError('Use 2:1 catalog photos')
 g,m=run(joblib.load(R/'sun.joblib'),[roi(im,v) for v,im in enumerate(imgs,1)],json.loads((R/'settings.json').read_text()))
 folder=Path(sys.argv[4]);folder.mkdir()
 for v,z in enumerate(m,1):c.imwrite(str(folder/f'crop{v}.png'),z)
 print('Review required. Product score',g)
