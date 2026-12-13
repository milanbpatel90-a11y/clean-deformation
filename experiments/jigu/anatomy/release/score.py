"""Offline scoring. Review provenance must be checked separately."""
import csv,sys,json,math,base64
from pathlib import Path
from io import BytesIO
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parent
fields='frame_width lens_width lens_height bridge_width temple_length'.split()
def physical(path):
    rows=list(csv.DictReader(open(path,encoding='utf-8-sig')))
    if not rows or len({r['product_id'].strip() for r in rows})!=len(rows):raise ValueError('Empty or duplicate product rows')
    errors=[];rejected=[]
    for r in rows:
        if not all(r[k].strip() for k in ['product_id','operator','instrument','photo_set','model_hash']) or r['unseen']!='yes':
            raise ValueError('Missing provenance or not unseen')
        measured=np.array([float(r['physical_'+k]) for k in fields])
        if not np.all(np.isfinite(measured)&(measured>0)):raise ValueError('Invalid physical measurements')
        if r['result']=='rejected':rejected.append(r['product_id']);continue
        if r['result']!='generated':raise ValueError('Unknown result')
        ai=np.array([float(r['ai_'+k]) for k in fields])
        if not np.all(np.isfinite(ai)&(ai>0)):raise ValueError('Invalid AI measurements')
        errors.append(abs(ai-measured))
    return dict(n=len(rows),rejected=rejected,errors_mm={k:dict(mae=float(np.mean(e)),worst=float(max(e))) for k,e in zip(fields,zip(*errors))})
def blind(path):
    rows=json.loads(Path(path).read_text())
    if not rows:raise ValueError('Empty review')
    scores={}
    for mode in ['pads','silhouette']:
        i=u=judged=absent=fp=fn=0
        for f in (root/'predictions').glob('*_'+mode+'.png'):
            if f.stem not in rows:continue
            r=rows.pop(f.stem)
            if not r['reviewer'].strip():raise ValueError('Reviewer missing')
            if r['state']=='unknown':continue
            p=np.asarray(Image.open(f))>0
            if r['state']=='absent' and mode=='pads':y=np.zeros_like(p)
            elif r['state']=='mask':
                y=np.asarray(Image.open(BytesIO(base64.b64decode(r['png'].split(',')[1]))).convert('RGBA'))[:,:,3]>=128
                if y.shape!=p.shape or not y.any():raise ValueError('Check mask size or content')
            else:raise ValueError('Bad decision')
            judged+=1;i+=int((p&y).sum());u+=int((p|y).sum())
            absent+=int(not y.any());fp+=int(p.any() and not y.any());fn+=int(y.any() and not p.any())
        scores[mode]=dict(judged=judged,absent=absent,false_positive_images=fp,missed_images=fn,pooled_iou=i/u if u else None)
    if rows:raise ValueError('Unexpected cases')
    return scores
if __name__=='__main__':
    file=Path(sys.argv[1])
    print(json.dumps((physical if file.suffix=='.csv' else blind)(file),indent=2))
