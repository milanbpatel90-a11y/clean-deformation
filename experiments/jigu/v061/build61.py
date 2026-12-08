import csv, json, hashlib, shutil, zipfile, io
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np, cv2
from PIL import Image
from prepare import rle
from temple_model import digest, read_csv

def write_csv(p, rows):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
def dilate(m,r):
    return cv2.dilate(m.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0
def erode(m,r):
    return cv2.erode(m.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0
def hard_candidate(t, frame, draft_frame=None, draft_legs=None):
    # Weak evidence: never assert all non-positive foreground is negative.
    scale=max(t.shape); margin=max(8,round(scale*.015)); core=erode(frame,max(2,round(scale*.002)))
    if draft_frame is not None: core &= draft_frame
    forbidden=dilate(t==1,margin)
    if draft_legs is not None: forbidden |= dilate(draft_legs,margin)
    return core & ~forbidden & (t==255)

def build():
    out=Path('data61'); assert not out.exists(); shutil.copytree('data6',out)
    (out/'baseline').mkdir();shutil.copy2('baseline/best.pt',out/'baseline/v6_best.pt');shutil.copy2('data6/training.csv',out/'baseline/v6_training.csv')
    rows=read_csv(out/'training.csv'); refs={};
    for folder in ['eye','sun']:
        p=Path(folder); coco=json.loads((p/'screened_neutral_coco_rle.json').read_text()); anns={a['candidate_id']:a for a in coco['annotations']}; ims={a['id']:a for a in coco['images']}
        for o in json.loads((p/'candidate_index.json').read_text()):
            if o['neutral_class']!='frame': continue
            a=anns[o['candidate_id']]; im=ims[a['image_id']]; assert im['file_name']==o['image']; assert o['image'] not in refs
            refs[o['image']]=(p,o,a,im)
    ds=zipfile.ZipFile('../eyewear_segmentation_1000_aiqa-20261203T062809Z-1-001.zip'); prefix=next(n for n in ds.namelist() if n.endswith('/manifest.csv')).rsplit('/',1)[0]+'/'
    files=set(ds.namelist()); audit=[]; (out/'review_previews').mkdir()
    for row in rows:
        t=np.array(Image.open(out/row['target'])); assert digest(out/row['target'])==row['target_sha256']; orig=t.copy(); h=np.zeros(t.shape,bool); evidence='none'; src=''; fhash=''; dfhash=''; dlhash=''
        if row['source_image'] in refs:
            p,o,a,im=refs[row['source_image']]; assert im['sha256']==row['image_sha256'] and o['product_group']==row['product_group']
            fn=p/o['mask_file']; assert digest(fn)==o['mask_sha256']; frame=np.array(Image.open(fn).convert('L'))>127;assert frame.shape==t.shape and np.array_equal(frame,rle(a['segmentation']));
            draft=[];dh=[]
            for kind in ['frames','legs']:
                name=prefix+'draft_masks/'+row['image_id']+'/'+kind+'.png'; b=ds.read(name) if name in files else None
                m=np.asarray(Image.open(io.BytesIO(b)).convert('L'))>127 if b else None
                if m is not None: assert m.shape==t.shape
                draft.append(m); dh.append(hashlib.sha256(b).hexdigest() if b else '')
            h=hard_candidate(t,frame,*draft); evidence='frame_plus_draft_frame_and_legs' if all(x is not None for x in draft) else 'single_frame_teacher_weak'; src=o['candidate_id']; fhash=o['mask_sha256'];dfhash,dlhash=dh
        t[h]=2; assert np.array_equal(t==1,orig==1) and np.array_equal(t==0,orig==0) and np.all(orig[h]==255)
        Image.fromarray(t).save(out/row['target']); row['target_sha256']=digest(out/row['target']);row['hard_negative_pixels']=int(h.sum());row['unknown_pixels']=int((t==255).sum());row['hard_negative_evidence']=evidence
        audit.append(dict(image_id=row['image_id'],category=row['category'],split=row['split'],product_group=row['product_group'],candidate_id=src,frame_sha256=fhash,draft_frame_sha256=dfhash,draft_legs_sha256=dlhash,hard_negative_pixels=int(h.sum()),evidence=evidence,review_status='unreviewed_weak_candidate'))
        if h.any():
            rgb=np.array(Image.open(out/row['image']).convert('RGB')); overlay=rgb.copy();
            for m,c in [(t==1,[30,220,100]),(h,[230,35,45])]:overlay[m]=(.45*rgb[m]+.55*np.array(c)).astype('uint8')
            prev=Image.fromarray(overlay);prev.thumbnail((600,400));prev.save(out/'review_previews'/f"{row['image_id']}.jpg",quality=90)
    write_csv(out/'training.csv',rows);write_csv(out/'hard_negative_audit.csv',audit)
    summary={'version':'6.1','images':len(rows),'hard_negative_images':sum(int(r['hard_negative_pixels'])>0 for r in rows),'pixels':{k:sum(int(r[k]) for r in rows) for k in ['positive_pixels','weak_negative_pixels','hard_negative_pixels','unknown_pixels']},'by_category_split':{c+'_'+s:{'images':sum(r['category']==c and r['split']==s for r in rows),'hard_negative_images':sum(r['category']==c and r['split']==s and int(r['hard_negative_pixels'])>0 for r in rows),'hard_negative_pixels':sum(int(r['hard_negative_pixels']) for r in rows if r['category']==c and r['split']==s)} for c in ['eyeglasses','sunglasses'] for s in ['train','proxy_val']},'independent_reference_masks':0,'source_license_verified':False,'baseline_checkpoint_sha256':digest(out/'baseline/v6_best.pt'),'baseline_manifest_sha256':digest(out/'baseline/v6_training.csv'),'evidence_counts':dict(Counter(r['evidence'] for r in audit if r['hard_negative_pixels']>0))}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':build()
