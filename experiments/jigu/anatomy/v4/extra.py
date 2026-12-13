from prepare import *
# geometry in 400 by 200 photo coordinates, wearer right then left
marks={
4:((26,55,31,67),(371,55,376,67),(182,87,174,111,3),(222,87,225,113,3)),
46:((24,46,34,60),(214,107,225,121),(105,89,96,105,3),None),
178:((26,55,41,64),(204,102,217,112),(109,87,98,107,3),None),
180:((41,72,54,79),(346,72,358,79),(177,86,170,112,5),(222,86,225,112,5)),
230:((25,57,33,66),(198,98,207,110),(103,99,100,115,3),None),
254:((25,51,37,60),(204,101,216,109),(109,87,102,106,3),None),
256:((32,74,44,82),(358,74,370,82),(182,91,175,116,4),(223,91,225,116,4)),
274:((32,74,42,83),(222,100,234,123),(110,104,101,121,3),None)}
def apply(z,d,folder):
    k=d['id'];a,b,p,q=marks[int(k[-6:])]
    im=cv2.imdecode(np.frombuffer(z.read('images/'+k+'.jpg'),np.uint8),1)
    m=cv2.imdecode(np.frombuffer(z.read('masks/'+k+'.png'),np.uint8),0)
    old=m.copy();s=m.shape[1]/400
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    m[(m==10)|(m==11)]=255
    for bbox,v,rim in [(a,9,4),(b,8,3)]:
        x,y,u,w=np.rint(np.array(bbox)*s).astype(int)
        m[m==v]=rim
        crop=m[y:w,x:u];crop[(g[y:w,x:u]<237)&~np.isin(crop,[1,2])]=v
    for guide,v in [(p,11),(q,10)]:
        if guide is None:continue
        x,y,u,w,r=np.rint(np.array(guide)*s).astype(int)
        tmp=np.zeros_like(m);cv2.line(tmp,(x,y),(u,w),1,2*r)
        m[(tmp>0)&(g<241)&(g>75)&~np.isin(m,[1,2,5])]=v
    path=folder/(k+'.png');cv2.imwrite(str(path),m,[16,3])
    return [k,d['flags'],'REVIEW_REQUIRED',int((m!=old).sum()),*[int((m==j).sum()) for j in range(8,12)],int((m==255).sum()),hashlib.sha256(path.read_bytes()).hexdigest()]
