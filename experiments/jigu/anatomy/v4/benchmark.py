from prepare import *
from predict import load,torch
from network import names
from collections import defaultdict
from time import perf_counter
import json
torch.set_num_threads(4)
net=load()
cache=np.load(root/'cache.npz')
X=cache['x'];Y=cache['y']
def mode(v):
    y=Y[[i for i,r in enumerate(rows) if split_name(r)=='train' and r['view']==v]]
    return np.stack([(y==i).sum(0) for i in range(10)]).argmax(0)
priors={str(i):mode(str(i)) for i in range(4)}
def cm(y,p):
    valid=y<10
    return np.bincount((y[valid].astype('int64')*10+p[valid]),minlength=100).reshape(10,10)
def div(a,b):
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b!=0)
def metrics(m):
    tp=np.diag(m);t=m.sum(1);p=m.sum(0)
    iou=div(tp,p+t-tp);dice=div(2*tp,p+t)
    return dict(miou=float(np.nanmean(iou[1:])),dice=float(np.nanmean(dice[1:])),pixel_acc=float(tp.sum()/m.sum()),foreground_iou=float(m[1:,1:].sum()/(m.sum()-m[0,0]))),[t,p,iou,dice,div(tp,p),div(tp,t)]
def write(name,header,records):
    with open(root/name,'w',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(records)
groups=defaultdict(list);samples=[];timings=[];store={}; gt=[]
with torch.inference_mode():
    for _ in range(10):net(torch.from_numpy(X[:1]).permute(0,3,1,2))
    for i,r in enumerate(rows):
        s=split_name(r)
        if s not in ['val','test','test_flagged','val_flagged']:continue
        x=torch.from_numpy(X[i:i+1]).permute(0,3,1,2)
        start=perf_counter()
        p=net(x).argmax(1)[0].numpy().astype('uint8')
        timings.append((perf_counter()-start)*1000)
        a=cm(Y[i],p);b=cm(Y[i],priors[r['view']])
        store[r['id']]=p
        keys=[s]
        if s=='test':keys+=['view_'+r['view'],r['category']]
        if s.startswith('test'):keys+=['test_all']
        for key in keys:groups[key].append((r['product'],a,b))
        x=metrics(a)[0]
        samples.append([r['id'],s,r['product'],r['category'],r['view'],r['flags'],*x.values(),int(np.isin(Y[i],[10,11,255]).sum())])
write('per_image.csv',['id','group','product','category','view','flags','present_union_miou','present_union_dice','pixel_accuracy','silhouette_iou','ignored_pixels'],samples)
result={};classes=[]
for key,items in groups.items():
    mat=sum(t[1] for t in items)
    result[key],arr=metrics(mat)
    result[key].update(n=len(items),products=len(set(t[0] for t in items)),prior_miou=metrics(sum(t[2] for t in items))[0]['miou'])
    for j in range(10):classes.append([key,names[j],*[t[j] for t in arr]])
    if key=='test':
        write('confusion.csv',['target_vs_prediction']+names[:10],[[names[j],*mat[j]] for j in range(10)])
        products=sorted(set(t[0] for t in items))
        stack=np.stack([sum(t[1] for t in items if t[0]==p) for p in products])
        rng=np.random.default_rng(27)
        vals=[metrics(stack[rng.integers(len(products),size=len(products))].sum(0))[0]['miou'] for _ in range(1000)]
        result[key]['bootstrap95']=np.percentile(vals,[2.5,97.5]).tolist()
write('classes.csv',['group','class','reference_pixels','predicted_pixels','iou','dice','precision','recall'],classes)
result['latency_ms']={'p50':np.median(timings).item(),'p95':np.percentile(timings,95).item()}
result['best_epoch']=torch.load(root/'jigu.pt',map_location='cpu',weights_only=True)['epoch']
(root/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
np.savez_compressed(root/'predictions_320x160.npz',**store)
print(json.dumps(result,indent=2))
