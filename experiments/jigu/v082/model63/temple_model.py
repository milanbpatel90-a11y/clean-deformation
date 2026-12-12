"""Experimental neutral temple semantic segmentation, not instance/laterality or production model."""
import csv, hashlib, json, random, math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SIZE=640

def read_csv(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def letterbox(im, size=SIZE, mask=False):
    w,h=im.size; s=min(size/w,size/h); nw,nh=max(1,round(w*s)),max(1,round(h*s)); x,y=(size-nw)//2,(size-nh)//2
    canvas=Image.new('L' if mask else 'RGB',(size,size),255 if mask else (255,255,255));canvas.paste(im.resize((nw,nh),Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR),(x,y));return np.array(canvas), (x,y,nw,nh,w,h)
def image_tensor(a):return torch.from_numpy(a.copy()).permute(2,0,1).float()/255
class TempleDataset(Dataset):
    def __init__(self,root,rows,size=SIZE,augment=False):self.root=Path(root);self.rows=rows;self.size=size;self.augment=augment
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];im=Image.open(self.root/r['image']).convert('RGB');gt=Image.open(self.root/r['target']).convert('L');assert im.size==gt.size
        a,_=letterbox(im,self.size);t,_=letterbox(gt,self.size,True)
        if self.augment and random.random()<.5:a=a[:,::-1].copy();t=t[:,::-1].copy()
        x=image_tensor(a)
        if self.augment:x=(x*random.uniform(.85,1.15)+random.uniform(-.06,.06)).clamp(0,1)
        return x,torch.from_numpy(t.copy()).long()
def block(a,b):return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU(),nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU())
class TempleUNet(nn.Module):
    def __init__(self):
        super().__init__();self.e1=block(3,16);self.e2=block(16,32);self.e3=block(32,64);self.mid=block(64,96);self.d3=block(160,64);self.d2=block(96,32);self.d1=block(48,16);self.head=nn.Conv2d(16,1,1)
    def forward(self,x):
        a=self.e1(x);b=self.e2(F.max_pool2d(a,2));c=self.e3(F.max_pool2d(b,2));d=self.mid(F.max_pool2d(c,2));
        for skip,layer in [(c,self.d3),(b,self.d2),(a,self.d1)]:d=layer(torch.cat((F.interpolate(d,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip),1))
        return self.head(d).squeeze(1)
def partial_loss(logits,t):
    # Balanced positive and weak-negative BCE; unknown and padding are never supervised.
    p=t==1;n=t==0; terms=[]
    if p.any():terms.append(F.softplus(-logits[p]).mean())
    if n.any():terms.append(F.softplus(logits[n]).mean())
    if not terms:raise ValueError('No supervised pixels')
    return torch.stack(terms).mean()
def check_data(root):
    root=Path(root);rows=read_csv(root/'training.csv');bench=read_csv(root/'benchmark/review.csv');assert len(rows)==77 and len(bench)==40
    sets=[{r['product_group'] for r in rows if r['split']==s} for s in ('train','proxy_val')]+[{r['product_group'] for r in bench}]
    assert all(not sets[i]&sets[j] for i in range(3) for j in range(i+1,3));assert len({r['image_sha256'] for r in rows+bench})==len(rows)+len(bench)
    for r in rows:
        assert digest(root/r['image'])==r['image_sha256'] and digest(root/r['target'])==r['target_sha256'];t=np.array(Image.open(root/r['target']));assert set(np.unique(t))<={0,1,255} and (t==1).any() and (t==0).any()
    for r in bench:assert digest(root/'benchmark'/r['image'])==r['image_sha256']
    return rows
@torch.no_grad()
def proxy_metrics(model,loader,device):
    model.eval();tot=[0,0,0,0];loss=[]
    for x,t in loader:
        x,t=x.to(device),t.to(device);z=model(x);loss.append(float(partial_loss(z,t)));p=z>=0
        for i,m in enumerate((p&(t==1),~p&(t==1),~p&(t==0),p&(t==0))):tot[i]+=int(m.sum())
    tp,fn,tn,fp=tot;return {'partial_loss':float(np.mean(loss)),'pseudo_positive_recall':tp/max(1,tp+fn),'weak_background_specificity':tn/max(1,tn+fp),'known_pixel_iou':tp/max(1,tp+fn+fp)}
def train(root,out,epochs=30,batch=4,size=SIZE,device=None,smoke=False):
    root,out=Path(root),Path(out);out.mkdir(parents=True,exist_ok=False);rows=check_data(root);random.seed(42);np.random.seed(42);torch.manual_seed(42);device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='proxy_val'];
    if smoke:tr=tr[:4];va=va[:2]
    dl=DataLoader(TempleDataset(root,tr,size,True),batch_size=batch,shuffle=True,num_workers=0);vl=DataLoader(TempleDataset(root,va,size),batch_size=batch,num_workers=0);model=TempleUNet().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4);amp=device.type=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=amp);history=[];best=math.inf
    for ep in range(epochs):
        model.train();losses=[]
        for x,t in dl:
            x,t=x.to(device),t.to(device);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp):loss=partial_loss(model(x),t)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            scaler.scale(loss).backward();scaler.step(opt);scaler.update();losses.append(float(loss.detach()))
        met=proxy_metrics(model,vl,device);rec={'epoch':ep+1,'train_partial_loss':float(np.mean(losses)),**met};history.append(rec);print(json.dumps(rec),flush=True)
        state={'state_dict':model.state_dict(),'size':size,'threshold':.5,'class':'visible_temple_union','status':'smoke_test_only' if smoke else 'experimental_weak_supervision_not_production','epoch':ep+1,'training_manifest_sha256':digest(root/'training.csv')}
        if met['partial_loss']<best:best=met['partial_loss'];torch.save(state,out/'best.pt')
        torch.save(state,out/'last.pt');(out/'history.json').write_text(json.dumps(history,indent=2))
    (out/'training_summary.json').write_text(json.dumps({'status':state['status'],'epochs':epochs,'train_images':len(tr),'proxy_images':len(va),'best_proxy_partial_loss':best,'independent_accuracy':None,'model_parameters':sum(p.numel() for p in model.parameters())},indent=2));return out/'best.pt'
def load_model(checkpoint,device):
    state=torch.load(checkpoint,map_location=device,weights_only=True);model=TempleUNet().to(device);model.load_state_dict(state['state_dict']);model.eval();return model,state
@torch.no_grad()
def predict(model,state,im,device):
    a,(x,y,nw,nh,w,h)=letterbox(im.convert('RGB'),state['size']);z=model(image_tensor(a)[None].to(device))[0,y:y+nh,x:x+nw];z=F.interpolate(z[None,None],size=(h,w),mode='bilinear',align_corners=False)[0,0];return (z.sigmoid()>=state['threshold']).cpu().numpy()
def benchmark(root,checkpoint,out):
    # Exhaustive visible temple union masks supplied independently; never substitute pseudo-labels.
    import cv2
    root,out=Path(root),Path(out);rows=check_data(root);bench=read_csv(root/'benchmark/review.csv');out.mkdir(parents=True,exist_ok=True)
    pending=[r['image_id'] for r in bench if r['review_status']!='verified_complete' or not r['reviewer'].strip() or not r['evidence'].strip() or not r['mask_sha256'].strip()]
    if pending:
        result={'status':'blocked_pending_independent_ground_truth','pending_images':pending,'verified_accuracy':None};(out/'benchmark.json').write_text(json.dumps(result,indent=2));return result
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model,state=load_model(checkpoint,device);assert state['status']=='experimental_weak_supervision_not_production' and state['training_manifest_sha256']==digest(root/'training.csv');results=[]
    for r in bench:
        im=Image.open(root/'benchmark'/r['image']).convert('RGB');mp=root/'benchmark'/r['mask'];assert digest(mp)==r['mask_sha256'];g=np.array(Image.open(mp).convert('L'));assert g.shape==(im.height,im.width) and set(np.unique(g))<={0,255};g=g>0;p=predict(model,state,im,device)
        tp=int((p&g).sum());fp=int((p&~g).sum());fn=int((~p&g).sum());union=tp+fp+fn
        # Boundary F1 at 0.5% image diagonal; no physical units.
        def edge(m):return m & ~cv2.erode(m.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool)
        pe,ge=edge(p),edge(g);tol=.005*math.hypot(*g.shape)
        if pe.any() and ge.any():
            pr=float((cv2.distanceTransform((~ge).astype('uint8'),cv2.DIST_L2,5)[pe]<=tol).mean());re=float((cv2.distanceTransform((~pe).astype('uint8'),cv2.DIST_L2,5)[ge]<=tol).mean());bf=2*pr*re/max(1e-12,pr+re)
        else:bf=1. if not pe.any() and not ge.any() else 0.
        results.append({'image_id':r['image_id'],'category':r['category'],'product_group':r['product_group'],'tp':tp,'fp':fp,'fn':fn,'iou':tp/union if union else 1.,'dice':2*tp/(2*tp+fp+fn) if union else 1.,'boundary_f1':bf,'ground_truth_empty':not g.any()})
    def aggregate(rs):
        t,f,n=(sum(r[k] for r in rs) for k in ['tp','fp','fn']);return {'images':len(rs),'micro_iou':t/(t+f+n) if t+f+n else None,'pixel_precision':t/(t+f) if t+f else None,'pixel_recall':t/(t+n) if t+n else None,'mean_dice':float(np.mean([r['dice'] for r in rs])),'mean_boundary_f1':float(np.mean([r['boundary_f1'] for r in rs])),'empty_gt_images':sum(r['ground_truth_empty'] for r in rs)}
    result={'status':'review_declared_benchmark_not_production_certification','overall':aggregate(results),'by_category':{c:aggregate([r for r in results if r['category']==c]) for c in ('eyeglasses','sunglasses')},'per_image':results};(out/'benchmark.json').write_text(json.dumps(result,indent=2));return result
