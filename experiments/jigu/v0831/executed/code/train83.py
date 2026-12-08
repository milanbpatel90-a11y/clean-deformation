"""Build an approved-only YOLO semantic dataset; never use unreviewed proposals as labels."""
from pathlib import Path
import json,base64,hashlib,io,shutil,collections,argparse
import numpy as np
from PIL import Image
NAMES=['background','left_lens','right_lens','left_rim','right_rim','bridge','left_temple','right_temple','left_hinge','right_hinge','left_nose_pad','right_nose_pad']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def decode_mask(encoded,w,h):
 raw=base64.b64decode(encoded,validate=True);im=Image.open(io.BytesIO(raw));assert im.size==(w,h),'mask dimension mismatch';a=np.array(im)
 if a.ndim==3:
  assert a.shape[2] in (3,4) and (a[:,:,0]==a[:,:,1]).all() and (a[:,:,0]==a[:,:,2]).all(),'mask is not grayscale'
  a=a[:,:,0]
 assert a.ndim==2 and np.isin(a,[*range(12),255]).all(),'unexpected class ID';return a.astype(np.uint8)
def gate(manifest,review):
 assert review['schema']=='jigu.v83-approved/1';rows={r['id']:r for r in manifest['rows']};seen=set();group_splits={};counts={s:collections.Counter() for s in ['train','val','test']};approved=[];rejected=[];groups={s:collections.defaultdict(set) for s in counts}
 for a in review['entries']:
  id=a['id'];assert id not in seen and id in rows,'duplicate or unknown ID';seen.add(id);r=rows[id]
  if a.get('status')!='approved':continue
  assert a.get('reviewer','').strip() and a.get('identity_checked') is True and a.get('visible_components_checked') is True,'explicit review incomplete'
  assert a['review_image_sha256']==r['review_image_sha256'],'image provenance mismatch';m=decode_mask(a['mask_png_b64'],r['width'],r['height']);assert np.any(m==0) and np.any((m>0)&(m<12)),'empty component mask'
  s=r['split'];assert group_splits.setdefault(r['group'],s)==s,'product split leakage'
  for c in range(1,12):
   n=int((m==c).sum());counts[s][c]+=n
   if n>=10:groups[s][c].add(r['group'])
  if s in ('val','test') and (m==255).mean()>.15:rejected.append({'id':id,'reason':'validation/test unknown fraction exceeds 15%'});continue
  approved.append((r,m))
 # Recalculate eligible counts after rejection.
 groups={s:collections.defaultdict(set) for s in counts};counts={s:collections.Counter() for s in counts}
 for r,m in approved:
  for c in range(1,12):
   n=int((m==c).sum());counts[r['split']][c]+=n
   if n>=10:groups[r['split']][c].add(r['group'])
 # minimum pilot only, not production; user can add more annotated products via a future manifest
 missing={s:[NAMES[c] for c in range(1,12) if len(groups[s][c])<minn] for s,minn in [('train',3),('val',1)]};eligible=not any(missing.values()) and len({r['group'] for r,m in approved if r['split']=='train'})>=10 and len({r['group'] for r,m in approved if r['split']=='val'})>=3
 report={'approved_images':len(approved),'by_split':dict(collections.Counter(r['split'] for r,m in approved)),'class_pixels':{s:{NAMES[c]:counts[s][c] for c in range(1,12)} for s in counts},'class_product_counts':{s:{NAMES[c]:len(groups[s][c]) for c in range(1,12)} for s in counts},'missing_pilot_support':missing,'excluded_reviewed':rejected,'pilot_training_allowed':eligible,'production_ready':False};return approved,report
def build(root,review_path,dest):
 root=Path(root);manifest=json.loads((root/'manifest.json').read_text());review=json.loads(Path(review_path).read_text());approved,report=gate(manifest,review);dest=Path(dest);dest.mkdir(parents=True,exist_ok=True);(dest/'gate_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));
 if not report['pilot_training_allowed']:raise RuntimeError('Pilot training blocked: insufficient approved class/product support; inspect gate_report.json')
 # Avoid stale dataset contents by requiring a new dataset path.
 if (dest/'images').exists():raise RuntimeError('Use a fresh destination; stale data is not allowed')
 for r,m in approved:
  s=r['split'];p=root/'images'/(r['id']+'.jpg');assert sha(p)==r['review_image_sha256'];(dest/'images'/s).mkdir(parents=True,exist_ok=True);(dest/'masks'/s).mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest/'images'/s/p.name);Image.fromarray(m).save(dest/'masks'/s/(r['id']+'.png'))
 y=f'path: {dest.resolve()}\ntrain: images/train\nval: images/val\n'+('test: images/test\n' if (dest/'images/test').exists() else '')+'masks_dir: masks\nnames:\n'+''.join(f'  {i}: {n}\n' for i,n in enumerate(NAMES));(dest/'data.yaml').write_text(y);return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='review83');p.add_argument('--reviews',required=True);p.add_argument('--output',required=True);p.add_argument('--train',action='store_true');a=p.parse_args();report=build(a.root,a.reviews,a.output)
 if a.train:
  import torch
  if not torch.cuda.is_available():raise RuntimeError('Select a GPU runtime for pilot training')
  from ultralytics import YOLO
  model=YOLO('yolo26n-sem.pt');model.train(data=str(Path(a.output,'data.yaml').resolve()),epochs=60,imgsz=1024,batch=2,device=0,workers=2,seed=83,fliplr=0.0,flipud=0.0,mosaic=0.0,project=str(Path(a.output,'runs').resolve()),name='jigu83_semantic_pilot');
  from evaluate83 import evaluate
  evaluate(Path(model.trainer.best),Path(a.output));print('Training complete; independently review per-class validation and holdout before enabling inference')
