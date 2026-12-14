from data import *
guides={int(s.split()[0]):list(map(int,s.split()[1:])) for s in (root/'guides.txt').read_text().splitlines()}
(root/'y').mkdir(exist_ok=True)
for r in rows:
 if r['split']!='train':continue
 k=r['id'];i=int(k[-6:]);z=cv2.imread(str(root/'rgb'/(k+'.png')))
 g=cv2.cvtColor(z,cv2.COLOR_BGR2GRAY)
 m=np.zeros_like(g)
 if i==93:m[:]=255
 if i in guides:
  a,b,c,d,rad=guides[i]
  for j in [11,10]:
   l=g if j==11 else g[:,::-1];q=m if j==11 else m[:,::-1]
   y,x=np.indices(g.shape);t=np.clip(((x-a)*(c-a)+(y-b)*(d-b))/((c-a)**2+(d-b)**2),0,1)
   dist=np.hypot(x-a-t*(c-a),y-b-t*(d-b))
   shape=dist<rad*np.sqrt(1-.68*(2*t-1)**2)
   fg=(l<243)&(l>60)
   q[(dist<=rad+2)&fg&~shape]=255
   q[shape&fg]=j
  if min((m==10).sum(),(m==11).sum())<45:print(i,(m==10).sum(),(m==11).sum())
 cv2.imwrite(str(root/'y'/(k+'.png')),m)
