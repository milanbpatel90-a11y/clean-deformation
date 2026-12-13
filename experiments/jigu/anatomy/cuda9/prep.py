import cv2 as c, numpy as np,csv,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
rows=[r for r in csv.DictReader(open(root/'index.csv')) if r['category']=='sunglasses' and r['view']=='3']
def prepare():
 assert len(rows)==len(set(r['product'] for r in rows))==50
 for d in ['rgb','labels','baseline']:(root/d).mkdir(exist_ok=True)
 for r in rows:
  k=r['id'];p=root.parent/'images'/(k+'.jpg')
  assert hashlib.sha256(p.read_bytes()).hexdigest()==r['source_sha256']
  a=c.imread(str(p));h,w=a.shape[:2]
  crop=c.resize(a[round(.3*h):round(.7*h),round(.375*w):round(.625*w)],(400,320),interpolation=c.INTER_AREA)
  c.imwrite(str(root/'rgb'/(k+'.png')),crop)
  old=c.imread(str(root.parent/'v7/sunglasses'/(k+'.png')),0)
  c.imwrite(str(root/'baseline'/(k+'.png')),old)
  if r['split']=='test':
   ref=c.imread(str(root.parent/'v7/reference'/(k+'.png')),0)
   c.imwrite(str(root/'labels'/(k+'.png')),c.resize(ref,(400,320),interpolation=0))
if __name__=='__main__':prepare()
