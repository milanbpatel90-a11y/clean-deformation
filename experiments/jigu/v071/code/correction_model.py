"""V6.1 controlled weak-supervision experiment. No certification or independent labels implied."""
import csv, json, math, random
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from temple_model import TempleDataset, TempleUNet, digest, read_csv, load_model, predict

WEIGHTS={'positive':.4,'background':.2,'component':.4}
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2))
def check_data(root):
    root=Path(root);rows=read_csv(root/'training.csv');old=read_csv(root/'baseline/v6_training.csv'); bench=read_csv(root/'benchmark/review.csv'); assert len(rows)==len(old)==77 and len(bench)==40
    summ=json.loads((root/'summary.json').read_text());assert digest(root/'baseline/v6_best.pt')==summ['baseline_checkpoint_sha256']; assert digest(root/'baseline/v6_training.csv')==summ['baseline_manifest_sha256']; old={r['image_id']:r for r in old}
    groups=[{r['product_group'] for r in rows if r['split']==s} for s in ['train','proxy_val']]+[{r['product_group'] for r in bench}];assert all(not groups[i]&groups[j] for i in range(3) for j in range(i+1,3));assert len({r['image_sha256'] for r in rows+bench})==117
    for r in rows:
        a=old[r['image_id']];assert all(a[k]==r[k] for k in ['image_sha256','product_group','category','split','positive_pixels','weak_negative_pixels']); assert digest(root/r['image'])==r['image_sha256'] and digest(root/r['target'])==r['target_sha256'];t=np.array(Image.open(root/r['target']));assert set(np.unique(t))<={0,1,2,255};assert all(int((t==v).sum())==int(r[k]) for v,k in [(0,'weak_negative_pixels'),(1,'positive_pixels'),(2,'hard_negative_pixels'),(255,'unknown_pixels')]);assert t.shape==np.array(Image.open(root/r['image']).convert('RGB')).shape[:2]
    for r in bench:assert digest(root/'benchmark'/r['image'])==r['image_sha256']
    return rows
class CorrectionDataset(TempleDataset):
    def __getitem__(self,i):
        x,t=super().__getitem__(i);confidence=1. if self.rows[i]['hard_negative_evidence']=='frame_plus_draft_frame_and_legs' else .5
        return x,t,torch.tensor(confidence,dtype=torch.float32)
def correction_loss(z,t,confidence):
    # Four states; absence of annotation is NOT a negative. Single-source hard negatives receive half weight.
    terms=[];weights=[]
    for v,key in [(1,'positive'),(0,'background'),(2,'component')]:
        m=t==v
        if not m.any():continue
        vals=F.softplus(-z[m] if v==1 else z[m]);
        if v==2:vals=vals*confidence[:,None,None].expand_as(z)[m]
        terms.append(vals.mean()*WEIGHTS[key]);weights.append(WEIGHTS[key])
    if not terms:raise ValueError('No supervised pixels')
    return sum(terms)/sum(weights)
@torch.no_grad()
def proxy(model,loader,device):
    model.eval();total=np.zeros(7,dtype=np.int64); losses=[]
    for x,t,c in loader:
        x,t,c=x.to(device),t.to(device),c.to(device);z=model(x);losses.append(float(correction_loss(z,t,c)));p=z>=0
        for i,m in enumerate([p&(t==1),t==1,p&(t==0),t==0,p&(t==2),t==2,p&(t==255)]):total[i]+=int(m.sum())
    tp,np_,fp,bg,hfp,hn,unk=map(int,total);return {'proxy_loss':float(np.mean(losses)),'positive_recall':tp/np_ if np_ else None,'weak_background_positive_rate':fp/bg if bg else None,'hard_negative_positive_rate':hfp/hn if hn else None,'unknown_predicted_pixels_at_model_resolution':unk}
def train(root,out,epochs=30,batch=4,size=640,device='cuda',smoke=False):
    root,out=Path(root),Path(out);rows=check_data(root);out.mkdir(parents=True,exist_ok=False);random.seed(42);np.random.seed(42);torch.manual_seed(42);device=torch.device(device)
    tr=[r for r in rows if r['split']=='train']; va=[r for r in rows if r['split']=='proxy_val']
    if smoke:tr=[r for r in tr if int(r['hard_negative_pixels'])>0][:4];va=[r for r in va if int(r['hard_negative_pixels'])>0][:2]
    assert any(int(r['hard_negative_pixels'])>0 for r in tr) and any(int(r['hard_negative_pixels'])>0 for r in va)
    dl=DataLoader(CorrectionDataset(root,tr,size,True),batch_size=batch,shuffle=True,num_workers=0);vl=DataLoader(CorrectionDataset(root,va,size),batch_size=batch,num_workers=0); model=TempleUNet().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4);amp=device.type=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=amp);history=[];best=math.inf
    for ep in range(epochs):
        model.train();losses=[]
        for x,t,c in dl:
            x,t,c=x.to(device),t.to(device),c.to(device);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp):loss=correction_loss(model(x),t,c)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            scaler.scale(loss).backward();scaler.step(opt);scaler.update();losses.append(float(loss.detach()))
        met=proxy(model,vl,device); rec={'epoch':ep+1,'train_loss':float(np.mean(losses)),**met};history.append(rec);print(json.dumps(rec),flush=True)
        state={'state_dict':model.state_dict(),'size':size,'threshold':.5,'class':'visible_temple_union','status':'smoke_only' if smoke else 'experimental_weak_component_supervision_not_production','epoch':ep+1,'training_manifest_sha256':digest(root/'training.csv'),'architecture':'TempleUNet_same_as_V6','initialization':'from_scratch_seed_42','loss_weights':WEIGHTS}
        if met['proxy_loss']<best:best=met['proxy_loss'];torch.save(state,out/'best.pt')
        torch.save(state,out/'last.pt');dump(out/'history.json',history)
    dump(out/'training_summary.json',{'status':state['status'],'epochs':epochs,'train_images':len(tr),'proxy_images':len(va),'best_proxy_loss':best,'independent_accuracy':None,'model_parameters':sum(p.numel() for p in model.parameters())});return out/'best.pt'
def counts(p,t):
    return {k:int(m.sum()) for k,m in [('predicted',p),('positive_hit',p&(t==1)),('positive_total',t==1),('background_hit',p&(t==0)),('background_total',t==0),('component_hit',p&(t==2)),('component_total',t==2),('unknown_hit',p&(t==255))]}
def aggregate(rows):
    d={k:sum(r[k] for r in rows) for k in ['predicted','positive_hit','positive_total','background_hit','background_total','component_hit','component_total','unknown_hit']}
    div=lambda a,b:a/b if b else None
    return {**d,'images':len(rows),'positive_recall':div(d['positive_hit'],d['positive_total']),'hard_negative_positive_rate':div(d['component_hit'],d['component_total']),'weak_background_positive_rate':div(d['background_hit'],d['background_total']),'predicted_unknown_fraction':div(d['unknown_hit'],d['predicted']),'predicted_area_ratio_vs_pseudo_positive':div(d['predicted'],d['positive_total'])}
def compare(root,checkpoint,out,device='cuda'):
    root,out=Path(root),Path(out);rows=check_data(root); model,state=load_model(checkpoint,device); assert state['training_manifest_sha256']==digest(root/'training.csv');base,bs=load_model(root/'baseline/v6_best.pt',device);assert bs['training_manifest_sha256']==digest(root/'baseline/v6_training.csv');assert state['threshold']==bs['threshold']==.5
    pred_dir=out/'comparisons';pred_dir.mkdir(exist_ok=True);results=[]
    for r in rows:
        if r['split']!='proxy_val':continue
        id=r['image_id'];im=Image.open(root/r['image']).convert('RGB');t=np.array(Image.open(root/r['target']));
        # Recompute baseline at its original resolution and compare to the exported prediction.
        p0=predict(base,bs,im,device);p1=predict(model,state,im,device); saved=np.array(Image.open(root/'baseline/proxy_predictions'/f'{id}_prediction.png').convert('L'))>127;assert p0.shape==p1.shape==saved.shape==t.shape
        for label,p in [('v6',p0),('v61',p1)]:
            results.append({'model':label,'image_id':id,'category':r['category'],'product_group':r['product_group'],**counts(p,t)})
            Image.fromarray(p.astype('uint8')*255).save(pred_dir/f'{id}_{label}.png')
        rgb=np.array(im);panels=[]
        for p in [None,p0,p1]:
            a=rgb.copy()
            if p is not None:
                a[p]=(.5*a[p]+.5*np.array([30,220,100])).astype('uint8');bad=p&(t==2);a[bad]=(.35*rgb[bad]+.65*np.array([240,30,30])).astype('uint8')
            pic=Image.fromarray(a);pic.thumbnail((600,400));panels.append(pic)
        canvas=Image.new('RGB',(sum(a.width for a in panels),max(a.height for a in panels)),'white'); x=0
        for a in panels:canvas.paste(a,(x,0));x+=a.width
        canvas.save(pred_dir/f'{id}_comparison.jpg',quality=92)
        results[-2]['baseline_saved_pixel_agreement']=float((saved==p0).mean());results[-1]['baseline_saved_pixel_agreement']=None
    summary={k:{c:aggregate([r for r in results if r['model']==k and (c=='overall' or r['category']==c)]) for c in ['overall','eyeglasses','sunglasses']} for k in ['v6','v61']};dump(out/'proxy_comparison.json',{'status':'weak_label_diagnostics_not_independent_accuracy','summary':summary,'per_image':results});return summary

def benchmark(root,checkpoint,out,device='cuda'):
    import cv2
    root,out=Path(root),Path(out);check_data(root);bench=read_csv(root/'benchmark/review.csv');pending=[r['image_id'] for r in bench if r['review_status']!='verified_complete' or not r['reviewer'].strip() or not r['evidence'].strip() or not r['mask_sha256'].strip()]
    if pending:
        result={'status':'blocked_pending_independent_ground_truth','pending_images':pending,'verified_accuracy':None};dump(out/'benchmark.json',result);return result
    model,state=load_model(checkpoint,device);base,bs=load_model(root/'baseline/v6_best.pt',device);assert state['status']=='experimental_weak_component_supervision_not_production' and state['training_manifest_sha256']==digest(root/'training.csv') and bs['training_manifest_sha256']==digest(root/'baseline/v6_training.csv');res=[]
    for r in bench:
        im=Image.open(root/'benchmark'/r['image']).convert('RGB');mp=root/'benchmark'/r['mask'];assert digest(mp)==r['mask_sha256'];g=np.array(Image.open(mp).convert('L'));assert g.shape==(im.height,im.width) and set(np.unique(g))<={0,255};g=g>0
        for name,m,s in [('v6',base,bs),('v61',model,state)]:
            p=predict(m,s,im,device);tp=int((p&g).sum());fp=int((p&~g).sum());fn=int((~p&g).sum());u=tp+fp+fn
            edge=lambda a:a&~cv2.erode(a.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool)
            pe,ge=edge(p),edge(g);tol=.005*math.hypot(*g.shape)
            if pe.any() and ge.any():
                pr=float((cv2.distanceTransform((~ge).astype('uint8'),cv2.DIST_L2,5)[pe]<=tol).mean());re=float((cv2.distanceTransform((~pe).astype('uint8'),cv2.DIST_L2,5)[ge]<=tol).mean());bf=2*pr*re/max(1e-12,pr+re)
            else:bf=1. if not pe.any() and not ge.any() else 0.
            res.append({'model':name,'image_id':r['image_id'],'category':r['category'],'product_group':r['product_group'],'tp':tp,'fp':fp,'fn':fn,'iou':tp/u if u else 1.,'dice':2*tp/(2*tp+fp+fn) if u else 1.,'boundary_f1':bf,'ground_truth_empty':not g.any()})
    def agg(rs):
        t,f,n=(sum(r[k] for r in rs) for k in ['tp','fp','fn']);return {'images':len(rs),'micro_iou':t/(t+f+n) if t+f+n else None,'pixel_precision':t/(t+f) if t+f else None,'pixel_recall':t/(t+n) if t+n else None,'mean_dice':float(np.mean([r['dice'] for r in rs])),'mean_boundary_f1':float(np.mean([r['boundary_f1'] for r in rs]))}
    result={'status':'review_declared_benchmark_not_production_certification','summary':{m:{c:agg([r for r in res if r['model']==m and (c=='overall' or r['category']==c)]) for c in ['overall','eyeglasses','sunglasses']} for m in ['v6','v61']},'per_image':res};dump(out/'benchmark.json',result);return result
