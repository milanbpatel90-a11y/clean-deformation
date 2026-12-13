from data import *
records=[r for r in csv.DictReader(open(root/'scores.csv')) if r['split']=='test' and r['reference']=='1']
def iou(r):
 inter=sum(int(r['inter'+s]) for s in ['10','11'])
 return inter/(sum(int(r[k+s]) for k in ['truth','pred'] for s in ['10','11'])-inter)
records.sort(key=iou)
sheet=np.full((875,918,3),248,np.uint8)
def label(x,y,t,size=.57):cv2.putText(sheet,t,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,(61,53,25),1,cv2.LINE_AA)
label(18,34,'JIGU   /   V5     +     FRONT VIEW     /     TEST PRODUCTS',.72)
for j,t in enumerate(['Source','Independent AI contour','V5 prediction']):label(18+j*300,69,t)
for j,idx in enumerate([0,5,10,15]):
 r=records[idx];k=r['id'];y=83+j*198
 im=crop(cv2.imread(str(root/'photos'/(k+'.jpg'))))[63:413]
 for a,d in enumerate(['','annotations','proposals']):
  z=im.copy()
  if d:
   m=crop(cv2.imread(str(root/d/(k+'.png')),0))[63:413]
   for part,c in [(10,[190,40,220]),(11,[206,149,0])]:
    z[m==part]=z[m==part]*.35+np.array(c)*.65
  sheet[y:y+168,18+a*300:306+a*300]=cv2.resize(z,(288,168),interpolation=cv2.INTER_AREA)
 label(18,y+187,k+'    /    Pad IoU %.1f%%'%(iou(r)*100),.5)
cv2.imwrite(str(root.parent/'Jigu-Nosepad-Examples.png'),sheet)
