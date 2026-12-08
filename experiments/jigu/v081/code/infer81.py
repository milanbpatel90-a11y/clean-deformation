import sys,json,time
from pathlib import Path
import numpy as np, cv2,torch
from PIL import Image
from v8 import load,sha
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'model63'))
from model62 import load62,probability,refine
class TempleAI:
 def __init__(self,root):
  self.root=Path(root);self.out=self.root/'ai_masks';self.out.mkdir(exist_ok=True);torch.set_num_threads(2);self.m,self.s=load62(self.root/'model63/best.pt','cpu');self.records={}
 def get(self,p,im):
  p=Path(p);dst=self.out/(p.stem+'.png');rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB);t=time.monotonic();prob=probability(self.m,self.s,Image.fromarray(rgb),'cpu');mask=refine(prob,rgb);cv2.imwrite(str(dst),mask.astype('uint8')*255);self.records[p.name]={'input_sha256':sha(p),'mask_sha256':sha(dst),'positive_pixels':int(mask.sum()),'seconds':round(time.monotonic()-t,3)};return mask.astype('uint8')
 def save(self):
  (self.out/'inference.json').write_text(json.dumps({'architecture':self.s['architecture'],'checkpoint_sha256':sha(self.root/'model63/best.pt'),'trained_task':'binary temple segmentation; weak teacher, not multi-component','images':len(self.records),'rows':self.records},indent=2))
