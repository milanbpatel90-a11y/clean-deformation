from prepare import *
base=np.load(root/'baseline.npz')
new=np.load(root/'predictions_320x160.npz')
groups={}
import collections
groups=collections.defaultdict(list)
def count(y,p):
    p=cv2.resize(p,y.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
    mat=cv2.calcHist([y,p],[0,1],None,[10,10],[0,10,0,10]).astype(np.int64)
    return mat
with ZipFile(sys.argv[1]) as z:
    for r in rows:
        if split_name(r) not in ('test','test_flagged'):continue
        k=r['id'];raw=z.read('masks/'+k+'.png')
        assert hashlib.sha256(raw).hexdigest()==r['mask_sha256']
        y=cv2.imdecode(np.frombuffer(raw,np.uint8),0)
        pair=np.stack([count(y,s[k]) for s in (base,new)])
        for key in (['primary',r['category'],'view_'+r['view']] if not r['flags'] else ['flagged'])+['all']:
            groups[key].append((r['product'],pair))
def scores(a):
    t=np.diagonal(a,axis1=-2,axis2=-1)
    u=a.sum(-1)+a.sum(-2)-t
    return np.divide(t,u,out=np.full(t.shape,np.nan),where=u>0)[:,1:]
rng=np.random.default_rng(19)
with open(root/'native.csv','w',newline='') as o:
    w=csv.writer(o);w.writerow(['group','images','products','v3_miou','v4_miou','change','delta_p025','delta_p975'])
    for k,items in groups.items():
        ids=sorted(set(t[0] for t in items))
        a=np.stack([sum(t[1] for t in items if t[0]==i) for i in ids])
        x=scores(a.sum(0));p,q=np.nanmean(x,axis=1)
        if k=='primary':
            np.savetxt(root/'native_parts.csv',np.column_stack([np.arange(1,10),x.T]),delimiter=',',header='class_id,v3_iou,v4_iou',comments='',fmt=['%d','%.6f','%.6f'])
        delta=[]
        for j in range(1000):
            v=np.nanmean(scores(a[rng.integers(len(ids),size=len(ids))].sum(0)),axis=1)
            delta.append(v[1]-v[0])
        w.writerow([k,len(items),len(ids),p,q,q-p,*np.percentile(delta,[2.5,97.5])])
