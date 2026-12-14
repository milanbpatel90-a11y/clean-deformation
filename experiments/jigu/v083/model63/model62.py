"""Experimental transfer learning, conservative boundary filter, common-split evaluation."""
import json,math,random,shutil
from pathlib import Path
import numpy as np,cv2,torch
from PIL import Image
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from torchvision.models import resnet18,ResNet18_Weights
from temple_model import digest,read_csv,letterbox,image_tensor,load_model,predict,block
from correction_model import counts,aggregate
from teacher62 import valid_inputs

def dump(p,o):Path(p).write_text(json.dumps(o,indent=2))
class TransferTemple(nn.Module):
    def __init__(self,pretrained=False):
        super().__init__();e=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None);self.stem=nn.Sequential(e.conv1,e.bn1,e.relu);self.pool=e.maxpool;self.l1=e.layer1;self.l2=e.layer2;self.l3=e.layer3;self.l4=e.layer4
        self.full=block(3,16);self.d3=block(512+256,128);self.d2=block(128+128,64);self.d1=block(64+64,32);self.d0=block(32+64,24);self.end=block(24+16,16);self.head=nn.Conv2d(16,1,1)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
    def encoder(self):return [self.stem,self.l1,self.l2,self.l3,self.l4]
    def forward(self,x):
        full=self.full(x);a=self.stem((x-self.mean)/self.std);b=self.l1(self.pool(a));c=self.l2(b);d=self.l3(c);z=self.l4(d)
        for skip,layer in [(d,self.d3),(c,self.d2),(b,self.d1),(a,self.d0),(full,self.end)]:z=layer(torch.cat([F.interpolate(z,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],1))
        return self.head(z).squeeze(1)
class Data62(Dataset):
    def __init__(self,root,out,rows,size,augment=False):self.root=Path(root);self.out=Path(out);self.rows=rows;self.size=size;self.aug=augment
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];im=Image.open(self.root/r['image']).convert('RGB');m=Image.open(self.out/r['target62']).convert('L');assert im.size==m.size;a,_=letterbox(im,self.size);t,_=letterbox(m,self.size,True)
        if self.aug and random.random()<.5:a=a[:,::-1].copy();t=t[:,::-1].copy()
        x=image_tensor(a)
        if self.aug:x=(x*random.uniform(.85,1.15)+random.uniform(-.06,.06)).clamp(0,1)
        return x,torch.from_numpy(t.copy()).long()
def loss62(z,t):
    # Known class transitions only; never supervise an unknown edge or ignored padding.
    z=z.float();known=t!=255;edge=torch.zeros_like(known);v=known[:,1:,:]&known[:,:-1,:]&((t[:,1:,:]==1)!=(t[:,:-1,:]==1));edge[:,1:,:]|=v;edge[:,:-1,:]|=v;v=known[:,:,1:]&known[:,:,:-1]&((t[:,:,1:]==1)!=(t[:,:,:-1]==1));edge[:,:,1:]|=v;edge[:,:,:-1]|=v
    terms=[];weights=[]
    for v,w in [(1,.45),(0,.15),(2,.40)]:
        m=t==v
        if m.any():
            l=F.softplus(-z[m] if v==1 else z[m]);e=1+edge[m].float();terms.append(w*(l*e).sum()/e.sum());weights.append(w)
    if not weights:raise ValueError('no supervised pixels')
    return sum(terms)/sum(weights)
@torch.no_grad()
def proxy(model,dl,device):
    model.eval();ls=[];tot=np.zeros(4,dtype=np.int64)
    for x,t in dl:
        x,t=x.to(device),t.to(device);z=model(x);ls.append(float(loss62(z,t)));p=z>=0
        for i,m in enumerate([p&(t==1),t==1,p&(t==2),t==2]):tot[i]+=int(m.sum())
    return {'proxy_loss':float(np.mean(ls)),'teacher_positive_recall':float(tot[0]/tot[1]) if tot[1] else None,'teacher_negative_positive_rate':float(tot[2]/tot[3]) if tot[3] else None}
def train(root,out,epochs=30,batch=2,size=640,device='cuda',pretrained=True,smoke=False):
    root,out=Path(root),Path(out);inputs={r['image_id']:r for r in valid_inputs(root)};rows=read_csv(out/'training62.csv');assert len({r['image_id'] for r in rows})==len(rows)
    for r in rows:
        assert all(r[k]==v for k,v in inputs[r['image_id']].items());assert digest(out/r['target62'])==r['target62_sha256'];t=np.asarray(Image.open(out/r['target62']));assert set(np.unique(t))<={0,1,2,255};assert (t==1).sum()==int(r['new_positive']) and (t==2).sum()==int(r['new_component_negative'])
    tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='proxy_val'];assert tr and va
    if smoke:tr=tr[:4];va=va[:2]
    else:
        assert all(any(r['category']==c and int(r['new_positive'])>0 for r in va) for c in ['eyeglasses','sunglasses']), 'Need usable positive proxy evidence for both categories; inspect teacher_audit.csv'
        assert all(any(r['category']==c and int(r['new_positive'])>0 for r in tr) and any(r['category']==c and int(r['new_component_negative'])>0 for r in tr) for c in ['eyeglasses','sunglasses'])
        assert pretrained,'Full run requires pretrained encoder'
    random.seed(42);np.random.seed(42);torch.manual_seed(42);dev=torch.device(device);m=TransferTemple(pretrained).to(dev);enc=[p for b in m.encoder() for p in b.parameters()];enc_ids={id(p) for p in enc};dec=[p for p in m.parameters() if id(p) not in enc_ids];opt=torch.optim.AdamW([{'params':enc,'lr':1e-4},{'params':dec,'lr':5e-4}],weight_decay=1e-4);dl=DataLoader(Data62(root,out,tr,size,True),batch_size=batch,shuffle=True);vl=DataLoader(Data62(root,out,va,size),batch_size=batch);amp=dev.type=='cuda';sc=torch.amp.GradScaler('cuda',enabled=amp);hist=[];best=math.inf
    for ep in range(epochs):
        m.train()
        for b in m.encoder():
            b.eval() # stabilize encoder batch norm for small batches
            for p in b.parameters():p.requires_grad_(ep>=3 or smoke)
        ls=[]
        for x,t in dl:
            x,t=x.to(dev),t.to(dev);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type,enabled=amp):z=m(x);loss=loss62(z,t)
            assert torch.isfinite(loss);sc.scale(loss).backward();sc.step(opt);sc.update();ls.append(float(loss.detach()))
        met=proxy(m,vl,dev);rec={'epoch':ep+1,'train_loss':float(np.mean(ls)),**met};hist.append(rec);print(json.dumps(rec),flush=True)
        state={'state_dict':m.state_dict(),'architecture':'ResNet18_UNet_full_resolution_skip','size':size,'threshold':.5,'epoch':ep+1,'pretrained':pretrained,'status':'smoke_only' if smoke else 'experimental_weak_teacher_not_production','training_manifest_sha256':digest(out/'training62.csv')}
        if met['proxy_loss']<best:best=met['proxy_loss'];torch.save(state,out/'best.pt')
        torch.save(state,out/'last.pt');dump(out/'history.json',hist)
    dump(out/'training_summary.json',{'status':state['status'],'epochs':epochs,'train_images':len(tr),'proxy_images':len(va),'best_proxy_loss':best,'model_parameters':sum(p.numel() for p in m.parameters()),'pretrained':pretrained,'independent_accuracy':None});return out/'best.pt'
def load62(p,device):
    s=torch.load(p,map_location=device,weights_only=True);m=TransferTemple(False).to(device);m.load_state_dict(s['state_dict']);m.eval();return m,s
@torch.no_grad()
def probability(m,s,im,device):
    a,(x,y,nw,nh,w,h)=letterbox(im.convert('RGB'),s['size']);z=m(image_tensor(a)[None].to(device))[0,y:y+nh,x:x+nw];return F.interpolate(z[None,None],(h,w),mode='bilinear',align_corners=False)[0,0].sigmoid().cpu().numpy()
def refine(prob,rgb):
    # Edge-aware guided smoothing; only remove uncertain raw pixels, never manufacture positive areas.
    raw=prob>=.5;guide=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('float32')/255;radius=max(2,round(max(raw.shape)*.002));ks=(2*radius+1,)*2;avg=lambda x:cv2.boxFilter(x,-1,ks,normalize=True);mu=avg(guide);mp=avg(prob);a=(avg(guide*prob)-mu*mp)/(avg(guide*guide)-mu*mu+.0025);b=mp-a*mu;guided=avg(a)*guide+avg(b);out=raw&((prob>=.70)|(guided>=.5));return out

def predictions(root,out,device='cuda',benchmark=False):
    root,out=Path(root),Path(out);base,s0=load_model(root/'baseline/v6_best.pt',device);old,s1=load_model(root/'baseline/v61_best.pt',device);m,s2=load62(out/'best.pt',device);assert s0['training_manifest_sha256']==digest(root/'baseline/v6_training.csv') and s1['training_manifest_sha256']==digest(root/'training.csv') and s2['training_manifest_sha256']==digest(out/'training62.csv');new={r['image_id']:r for r in read_csv(out/'training62.csv')};rows=read_csv(root/'training.csv');pdir=out/'comparisons';pdir.mkdir(exist_ok=True);res=[];newres=[]
    for r in rows:
        if r['split']!='proxy_val':continue
        i=r['image_id'];im=Image.open(root/r['image']).convert('RGB');rgb=np.asarray(im);t=np.asarray(Image.open(root/r['target']));p=probability(m,s2,im,device);ps={'v6':predict(base,s0,im,device),'v61':predict(old,s1,im,device),'v63_raw':p>=.5,'v63_refined':refine(p,rgb)};panels=[im.copy()]
        for name,mask in ps.items():
            meta={'model':name,'image_id':i,'category':r['category'],'product_group':r['product_group']};res.append({**meta,**counts(mask,t)})
            if i in new:newres.append({**meta,**counts(mask,np.asarray(Image.open(out/new[i]['target62'])))})
            Image.fromarray(mask.astype('uint8')*255).save(pdir/f'{i}_{name}.png');a=rgb.copy();a[mask]=(.5*rgb[mask]+.5*np.array([20,220,80])).astype('uint8');panels.append(Image.fromarray(a))
        for p0 in panels:p0.thumbnail((480,240))
        canvas=Image.new('RGB',(sum(p0.width for p0 in panels),max(p0.height for p0 in panels)));x=0
        for p0 in panels:canvas.paste(p0,(x,0));x+=p0.width
        canvas.save(pdir/f'{i}_comparison.jpg',quality=90)
    agg=lambda rs:{name:{cat:aggregate([r for r in rs if r['model']==name and (cat=='overall' or r['category']==cat)]) for cat in ['overall','eyeglasses','sunglasses']} for name in ['v6','v61','v63_raw','v63_refined']}
    dump(out/'proxy_comparison.json',{'status':'weak_label_diagnostics_not_accuracy','common_v61_labels':agg(res),'new_teacher_labels':agg(newres),'per_image_common':res,'per_image_new':newres});return agg(res)

def independent_benchmark(root,out,device='cuda'):
    root,out=Path(root),Path(out);rows=read_csv(root/'benchmark/review.csv');pending=[r['image_id'] for r in rows if r['review_status']!='verified_complete' or not r['reviewer'].strip() or not r['evidence'].strip() or not r['mask_sha256'].strip()]
    if pending:
        result={'status':'blocked_pending_independent_ground_truth','pending_images':pending,'verified_accuracy':None};dump(out/'benchmark.json',result);return result
    valid_inputs(root);a,sa=load_model(root/'baseline/v6_best.pt',device);b,sb=load_model(root/'baseline/v61_best.pt',device);m,s=load62(out/'best.pt',device);assert s['status']=='experimental_weak_teacher_not_production' and s['training_manifest_sha256']==digest(out/'training62.csv');records=[]
    for r in rows:
        im=Image.open(root/'benchmark'/r['image']).convert('RGB');mp=root/'benchmark'/r['mask'];assert digest(mp)==r['mask_sha256'];g=np.asarray(Image.open(mp).convert('L'));assert g.shape==(im.height,im.width) and set(np.unique(g))<={0,255};g=g>0;pr=probability(m,s,im,device)
        for name,p in [('v6',predict(a,sa,im,device)),('v61',predict(b,sb,im,device)),('v62_raw',pr>=.5),('v62_refined',refine(pr,np.asarray(im)))]:
            tp,fp,fn=(int(v.sum()) for v in [p&g,p&~g,~p&g]);u=tp+fp+fn;edge=lambda x:x&~cv2.erode(x.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool);pe,ge=edge(p),edge(g);tol=.005*math.hypot(*g.shape)
            if pe.any() and ge.any():
                prec=float((cv2.distanceTransform((~ge).astype('uint8'),cv2.DIST_L2,5)[pe]<=tol).mean());rec=float((cv2.distanceTransform((~pe).astype('uint8'),cv2.DIST_L2,5)[ge]<=tol).mean());bf=2*prec*rec/max(1e-12,prec+rec)
            else:bf=float(not pe.any() and not ge.any())
            records.append({'model':name,'image_id':r['image_id'],'category':r['category'],'tp':tp,'fp':fp,'fn':fn,'iou':tp/u if u else 1.,'dice':2*tp/(2*tp+fp+fn) if u else 1.,'boundary_f1':bf})
    def agg(rs):
        t,f,n=[sum(r[k] for r in rs) for k in ['tp','fp','fn']];return {'images':len(rs),'micro_iou':t/(t+f+n) if t+f+n else None,'precision':t/(t+f) if t+f else None,'recall':t/(t+n) if t+n else None,'mean_dice':float(np.mean([r['dice'] for r in rs])),'mean_boundary_f1':float(np.mean([r['boundary_f1'] for r in rs]))}
    result={'status':'review_declared_benchmark_not_production_certification','summary':{n:{c:agg([r for r in records if r['model']==n and (c=='overall' or r['category']==c)]) for c in ['overall','eyeglasses','sunglasses']} for n in ['v6','v61','v62_raw','v62_refined']},'per_image':records};dump(out/'benchmark.json',result);return result
