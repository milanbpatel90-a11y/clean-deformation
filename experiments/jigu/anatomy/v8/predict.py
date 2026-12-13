from model import *
import joblib
def roi(im,v):
 h,w=im.shape[:2];x=[0,60,12,150][v]
 return c.resize(im[round(.3*h):round(.7*h),round(w*x/400):round(w*(x+100)/400)],(200,160),interpolation=c.INTER_AREA)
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
def predict(photos):
 if len(photos)!=3 or any(x is None or abs(x.shape[1]/x.shape[0]-2)>.05 for x in photos):raise ValueError('Expected matching 2:1 angled, side and folded catalog photos')
 gate=joblib.load(root/'gate.joblib')
 score=float(gate.predict_proba([product([roi(im,v) for v,im in enumerate(photos,1)])])[0,1])
 ck=torch.load(root/'folded.pt',map_location='cpu',weights_only=True)
 im=photos[2];h,w=im.shape[:2]
 full=np.zeros((h,w),np.uint8)
 region=full[round(.3*h):round(.7*h),round(.375*w):round(.625*w)]
 crop=c.resize(im[round(.3*h):round(.7*h),round(.375*w):round(.625*w)],(400,320),interpolation=c.INTER_AREA)
 m=clean(infer(ck['models'],crop),ck['threshold'])
 if score<.35:m[:]=0
 region[:]=c.resize(m,region.shape[::-1],interpolation=c.INTER_NEAREST)
 return score,m,full
if __name__=='__main__':
 if len(sys.argv)!=5:sys.exit('python predict.py angled.jpg side.jpg folded.jpg output.png')
 if Path(sys.argv[4]).suffix.lower()!='.png':raise ValueError('Use PNG')
 prob,m,out=predict([c.imread(p) for p in sys.argv[1:4]])
 with open(sys.argv[4],'xb') as f:f.write(c.imencode('.png',out)[1])
 print('Requires review. Product score',prob)
