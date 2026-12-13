from core import *
import base64,json
def url(x,ext='.png'):
 return 'data:image/'+('jpeg' if ext=='.jpg' else 'png')+';base64,'+base64.b64encode(c.imencode(ext,x)[1]).decode()
def mark(m):
 out=np.zeros((*m.shape,4),np.uint8)
 for k,col in [(10,[177,47,238,170]),(11,[205,160,0,170]),(1,[48,161,245,170])]:out[m==k]=col
 return url(out)
q={r['id']:r['status'] for r in csv.DictReader(open('queue.csv'))}
db=[]
for r in csv.DictReader(open('index.csv')):
 k=r['id'];f=k+'.png';v=int(r['view'])
 if v:
  im=c.imread('crops/'+f);m=c.imread('labels/'+f,0);p=c.imread('predictions/'+f,0)
 else:
  im=c.imread('../v5/rgb/'+f)
  # Front has distinct vertical bounds.
  def load(a):
   z=c.imread('../v5/'+a+'/'+f,0);h,w=z.shape
   return c.resize(z[round(.31*h):round(.71*h),round(.375*w):round(.625*w)],(160,128),interpolation=c.INTER_NEAREST_EXACT)
  m=load('annotations');p=load('proposals')
  q[k]='HOLD' if (m==255).all() else 'DISAGREE' if bool(p.any())!=bool(((m>0)&(m!=255)).any()) else 'REVIEW'
 db.append([k,v,r['category'],r['split'],q[k],url(im),mark(m),mark(p)])
Path('../Jigu-1000-Review.html').write_text(Path('ui.html').read_text().replace('/*DATABASE*/',json.dumps(db,separators=(',',':'))))
