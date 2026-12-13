from pathlib import Path
import numpy as np, cv2 as c,csv,hashlib
root=Path(__file__).resolve().parent
rows=[r for r in csv.DictReader(open(root/'index.csv')) if r['view']!='0']
guides={a:b for a,*b in [list(map(int,s.split())) for s in (root/'points.txt').read_text().splitlines()]}
def roi(im,v):
 h,w=im.shape[:2];x=[0,60,12,150][v]
 return im[round(h*.3):round(h*.7),round(w*x/400):round(w*(x+100)/400)]
def guide(im,i,v):
 m=np.zeros((160,200),np.uint8)
 if i not in guides:return m
 a,b,r,x,y,u,w,j,k,l=guides[i]
 if i in [93,937] or (v==2 and u==0) or (i+v==563):return m+255
 g=c.cvtColor(im,c.COLOR_BGR2GRAY)
 shapes=[[],[(a,b,r,12,23,11)],[(x,y,u,w,14,1)],[(j,k,l,14,19,11),(100-j,k,l,14,-19,10)]][v]
 for X,Y,U,W,angle,label in shapes:
  t=np.zeros_like(m);c.ellipse(t,(X*2,Y*2),(U*2,W*2),angle,0,360,1,-1)
  mask=(t>0)&(g<244)&(g>58)
  m[(c.dilate(t,np.ones((7,7),np.uint8))>0)&(g<244)]=255
  m[mask]=label
 if not np.isin(m,[1,10,11]).any():m[:]=255
 return m
def features(im,v):
 # Dense local color, edge, context and position features at 100 x 80.
 z=c.resize(im,(100,80),interpolation=c.INTER_AREA)
 g=c.cvtColor(z,c.COLOR_BGR2GRAY).astype('float32')
 y,x=np.indices(g.shape,dtype='float32')
 f=[g,z.max(2)-z.min(2),x,y,x*0+v]
 for n in [3,9,19,35]:
  mu=c.blur(g,(n,n));f.extend([mu,c.blur(g*g,(n,n))-mu*mu,c.blur((g<100).astype('float32'),(n,n)),c.blur((g>242).astype('float32'),(n,n))])
 for dx,dy in [(1,0),(0,1),(1,1),(1,-1)]:
  for d in [4,10]:
   for sign in [1,-1]:f.append(np.roll(g,(dy*d*sign,dx*d*sign),(0,1)))
 return np.ascontiguousarray(np.dstack(f).reshape(8000,-1),dtype='float32')
def predict(net,im,v):
 votes=net.getVotes(features(im,v),0)[1:,1].reshape(80,100).astype('float32')
 p=c.GaussianBlur(votes/64,(5,5),1)
 return c.resize(p,(200,160))
def decode(p,t,v):
 n,l,s,_=c.connectedComponentsWithStats((p>=t).astype('uint8'))
 m=np.zeros_like(l,dtype='uint8')
 for j in range(1,n):
  if s[j,4]>=40:m[l==j]=1 if v==2 else 11
 if v==3:m[:,100:]*=0;m[:,100:]=np.where(np.isin(l[:,100:],np.where(s[:,4]>=40)[0][1:]),10,0)
 return m
if __name__=='__main__':
 for a in ['crops','labels','predictions']:(root/a).mkdir(exist_ok=True)
 for r in rows:
  v=int(r['view']);k=r['id'];i=int(k[-6:])-v
  src=root.parent/'images'/(k+'.jpg')
  assert hashlib.sha256(src.read_bytes()).hexdigest()==r['source_sha256']
  im=c.resize(roi(c.imread(str(src)),v),(200,160),interpolation=c.INTER_AREA)
  c.imwrite(str(root/'crops'/(k+'.png')),im)
  c.imwrite(str(root/'labels'/(k+'.png')),guide(im,i,v))
