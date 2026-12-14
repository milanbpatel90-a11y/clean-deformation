"""Evaluate a trained semantic checkpoint against reviewed masks only; ignore 255."""
from pathlib import Path
import json,hashlib,numpy as np,cv2
from PIL import Image
from train83 import NAMES,sha

def evaluate(weights,dest):
 from ultralytics import YOLO
 model=YOLO(str(weights));assert model.task=='semantic' and [model.names[i] for i in range(len(model.names))]==NAMES
 result={'checkpoint_sha256':sha(weights),'schema':NAMES,'production_ready':False,'splits':{}}
 for split in ['val','test']:
  ims=sorted((dest/'images'/split).glob('*.jpg'));cm=np.zeros((12,12),np.int64)
  for p in ims:
   g=np.array(Image.open(dest/'masks'/split/(p.stem+'.png')));r=model.predict(str(p),imgsz=1024,device=0,verbose=False)[0];m=r.semantic_mask.data.cpu().numpy().squeeze();m=cv2.resize(m.astype('uint8'),(g.shape[1],g.shape[0]),interpolation=cv2.INTER_NEAREST);good=g!=255;assert np.isin(m,range(12)).all();cm+=np.bincount(g[good].astype(np.int64)*12+m[good],minlength=144).reshape(12,12)
  tp=cm.diagonal();den=cm.sum(0)+cm.sum(1)-tp;ious={n:float(tp[i]/den[i]) if cm.sum(1)[i]>0 and den[i]>0 else None for i,n in enumerate(NAMES)};present=[ious[n] for n in NAMES[1:] if ious[n] is not None];result['splits'][split]={'images':len(ims),'component_iou':ious,'component_mean_iou':float(np.mean(present)) if present else None,'missing_ground_truth_classes':[n for i,n in enumerate(NAMES[1:],1) if cm.sum(1)[i]==0],'confusion_matrix':cm.tolist()}
 (dest/'pilot_eval.json').write_text(json.dumps(result,indent=2));return result
