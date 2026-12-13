import numpy as np, cv2, csv,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
rows=[r for r in csv.DictReader(open(root/'index.csv')) if r['view']=='0']
def crop(im):
 h,w=im.shape[:2]
 return im[round(.31*h):round(.71*h),round(.375*w):round(.625*w)]
def down(im):
 return cv2.resize(crop(im),(160,128),interpolation=cv2.INTER_AREA)
