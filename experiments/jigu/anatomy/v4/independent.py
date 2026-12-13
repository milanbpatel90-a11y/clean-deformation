"""Score frozen V4 against separately supplied verified test masks, never against V2 substitutes."""
from prepare import *
from predict import load,predict,torch
import json
torch.set_num_threads(4)
net=load()
folder=Path(sys.argv[2]).resolve()
refs=list(csv.DictReader(open(folder/'verified.csv')))
by_id={r['id']:r for r in rows if r['split']=='test'}
if not refs or len(set(r['id'] for r in refs))!=len(refs):raise ValueError('Empty or duplicate references')
mat=np.zeros((12,12),np.int64)
with ZipFile(sys.argv[1]) as z:
    for r in refs:
        key=r['id'];entry=by_id[key]
        if r['review_status']!='INDEPENDENT_VERIFIED' or not r['reviewer'].strip():raise ValueError('Missing independent review')
        src=z.read('images/'+key+'.jpg')
        if hashlib.sha256(src).hexdigest()!=entry['source_sha256'] or r['source_sha256']!=entry['source_sha256']:raise ValueError('Source mismatch')
        raw=(folder/(key+'.png')).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=r['reference_sha256']:raise ValueError('Mask hash mismatch')
        y=cv2.imdecode(np.frombuffer(raw,np.uint8),-1)
        if y is None or y.dtype!=np.uint8 or y.shape!=(int(entry['height']),int(entry['width'])) or np.bincount(y.ravel(),minlength=256)[12:255].sum():raise ValueError('Bad mask')
        if np.array_equal(y,cv2.imdecode(np.frombuffer(z.read('masks/'+key+'.png'),np.uint8),0)):raise ValueError('Reference is identical to a V2 proposal')
        if not np.any((y>0)&(y<12)):raise ValueError('Blank reference')
        pred=predict(net,cv2.imdecode(np.frombuffer(src,np.uint8),1))
        mat+=cv2.calcHist([y,pred],[0,1],None,[12,12],[0,12,0,12]).astype(np.int64)
tp=mat.diagonal();union=mat.sum(0)+mat.sum(1)-tp
print(json.dumps(dict(images=len(refs),products=len({by_id[r['id']]['product'] for r in refs}),iou_by_class=[float(a/b) if b else None for a,b in zip(tp,union)],counts=mat.tolist())))
