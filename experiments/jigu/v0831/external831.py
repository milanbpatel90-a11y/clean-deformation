"""Optional GPU evidence runner. Requires permitted facebook/sam3 access. Never auto-approves."""
import argparse, hashlib, json, time, os
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import Sam3Model, Sam3Processor
from glasses_detector import GlassesSegmenter
PROMPTS={'sam_full':'eyeglasses or sunglasses','sam_lens':'eyeglass lens','sam_rim':'eyeglass rim','sam_bridge':'eyeglass bridge','sam_temple':'eyeglass temple arm','sam_hinge':'eyeglass hinge','sam_pad':'eyeglass nose pad'}
GD={'gd_full':'full','gd_lens':'lenses','gd_temple':'legs','gd_frame':'frames'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(root,out,model_id='facebook/sam3',limit=0):
 root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True);manifest=json.loads((root/'manifest.json').read_text());assert torch.cuda.is_available(),'Select GPU runtime';device='cuda'
 model=Sam3Model.from_pretrained(model_id,torch_dtype=torch.float32).to(device).eval();processor=Sam3Processor.from_pretrained(model_id)
 detectors={k:GlassesSegmenter(kind=v,size='medium',device='cpu') for k,v in GD.items()}
 rows=manifest['rows'][:limit or None];logs=[]
 for i,r in enumerate(rows):
  p=root/'images'/f"{r['id']}.jpg";assert sha(p)==r['review_image_sha256'];dst=out/f"{r['id']}.npz";h,w=r['height'],r['width'];t=time.monotonic()
  if dst.exists():
   with np.load(dst,allow_pickle=False) as z:
    if str(z['image_sha256'])==sha(p) and set(z.files)=={'image_sha256',*PROMPTS,*GD} and all(z[k].shape==(h,w) for k in [*PROMPTS,*GD]):logs.append({'id':r['id'],'status':'cached','sha256':sha(dst)});continue
  im=Image.open(p).convert('RGB');result={};errors=[];scores={}
  for key,prompt in PROMPTS.items():
   try:
    inputs=processor(images=im,text=prompt,return_tensors='pt').to(device)
    with torch.inference_mode():pred=model(**inputs)
    outp=processor.post_process_instance_segmentation(pred,threshold=.5,mask_threshold=.5,target_sizes=inputs['original_sizes'].tolist())[0];m=outp['masks'].detach().cpu().numpy();assert m.ndim==3 and m.shape[1:]==(h,w),m.shape
    result[key]=np.any(m>0,axis=0) if len(m) else np.zeros((h,w),bool);scores[key]=outp['scores'].detach().cpu().tolist();del pred,inputs,outp
   except Exception as e:errors.append({'key':key,'error':str(e)[:300]})
  for key,det in detectors.items():
   try:
    with torch.inference_mode():m=det.predict(im,format='bool')
    m=np.asarray(m.detach().cpu() if hasattr(m,'detach') else m).squeeze();assert m.shape==(h,w),m.shape;result[key]=m.astype(bool)
   except Exception as e:errors.append({'key':key,'error':str(e)[:300]})
  if result:np.savez_compressed(dst,image_sha256=np.array(sha(p)),**result)
  logs.append({'id':r['id'],'status':'complete' if not errors else 'partial','keys':sorted(result),'positive_pixels':{k:int(v.sum()) for k,v in result.items()},'sam_scores':scores,'errors':errors,'seconds':round(time.monotonic()-t,2),'sha256':sha(dst) if dst.exists() else None});(out/'inference_log.json').write_text(json.dumps({'model_id':model_id,'revision':getattr(model.config,'_commit_hash',None),'torch':torch.__version__,'rows':logs},indent=2));print(i+1,len(rows),r['id'],logs[-1]['status'],flush=True)
 (out/'inference_log.json').write_text(json.dumps({'model_id':model_id,'revision':getattr(model.config,'_commit_hash',None),'torch':torch.__version__,'rows':logs},indent=2));print('Completed external evidence attempts:',len(logs))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('out');p.add_argument('--model-id',default='facebook/sam3');p.add_argument('--limit',type=int,default=0);a=p.parse_args();run(a.root,a.out,a.model_id,a.limit)
