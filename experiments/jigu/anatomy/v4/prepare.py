"""Verify local data and prepare a compact training cache."""
from pathlib import Path
from zipfile import ZipFile
import csv, hashlib, sys
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
root=Path(__file__).resolve().parent
rows=list(csv.DictReader(open(root/'index.csv')))
def split_name(r):
    if 'REJECTED' in r['source_status']: return 'excluded'
    return r['split']+('_flagged' if r['flags'] else '')
def get(r):
    k=r['id']
    arr=[]
    for folder,ext,field in [('images','.jpg','source_sha256'),('masks','.png','mask_sha256')]:
        raw=z.read(folder+'/'+k+ext)
        assert hashlib.sha256(raw).hexdigest()==r[field],k
        a=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR if folder=='images' else cv2.IMREAD_UNCHANGED)
        assert a.shape[:2]==(int(r['height']),int(r['width']))
        if folder=='images':
            arr.append(cv2.resize(a,(320,160),interpolation=cv2.INTER_AREA)[:,:,::-1])
        else:
            assert a.ndim==2 and a.dtype==np.uint8 and not np.bincount(a.ravel(),minlength=256)[12:255].any()
            arr.append(cv2.resize(a,(320,160),interpolation=cv2.INTER_NEAREST_EXACT))
    return arr
if __name__=='__main__':
    assert len(rows)==len({r['id'] for r in rows})==len({r['source_sha256'] for r in rows})==1000
    assert len({r['product'] for r in rows})==len({(r['product'],r['split']) for r in rows})==250
    with ZipFile(sys.argv[1]) as z,ThreadPoolExecutor(6) as pool:
        ims,masks=map(np.stack,zip(*pool.map(get,rows)))
    np.savez(root/'cache.npz',x=ims,y=masks)
    for s in sorted(set(map(split_name,rows))):
        idx=[i for i,r in enumerate(rows) if split_name(r)==s]
        print(s,len(idx),np.bincount(masks[idx].ravel(),minlength=12)[:12].tolist())
