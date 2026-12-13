from prepare import rows,split_name,root
from network import *
import time,sys,csv,numpy as np
torch.set_num_threads(6)
torch.manual_seed(743)
np.random.seed(743)
data=np.load(root/'cache.npz')
X=torch.from_numpy(data['x']).permute(0,3,1,2)
Y=torch.from_numpy(data['y']).long()
def indices(group):return torch.tensor([i for i,r in enumerate(rows) if split_name(r)==group])
tr=indices('train');va=indices('val')
assert len(tr)==626 and len(va)==145
net=Jigu().to(memory_format=torch.channels_last)
bs=24
epochs=int(sys.argv[1]) if len(sys.argv)>1 else 24
opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
sched=torch.optim.lr_scheduler.OneCycleLR(opt,.004,epochs=epochs,steps_per_epoch=(len(tr)+bs-1)//bs,pct_start=.13)
freq=torch.bincount(Y[tr].reshape(-1))[:10]
weights=(freq.float().max()/freq).pow(.45)
print('Training images',len(tr),'Parameters',sum(p.numel() for p in net.parameters()),'Weights',weights.tolist(),flush=True)
best=-1
with open(root/'history.csv','w') as out:
    log=csv.writer(out);log.writerow(['epoch','train_loss','val_9class_miou','seconds'])
    for ep in range(epochs):
        start=time.monotonic();net.train();loss_sum=0
        for ids in tr[torch.randperm(len(tr))].split(bs):
            x=X[ids];y=Y[ids]
            dx,dy=np.random.randint(-5,6),np.random.randint(-3,4)
            x=x.roll((dy,dx),(2,3));y=y.roll((dy,dx),(1,2))
            if dx:x[:,:,:,:dx if dx>0 else 0]=245
            if dx<0:x[:,:,:,dx:]=245
            if dy>0:x[:,:,:dy,:]=245
            if dy<0:x[:,:,dy:,:]=245
            if dx>0:y[:,:,:dx]=0
            if dx<0:y[:,:,dx:]=0
            if dy>0:y[:,:dy,:]=0
            if dy<0:y[:,dy:,:]=0
            x=245.-(245.-x.float())*(.78+.38*torch.rand(len(ids),1,1,1))
            opt.zero_grad(set_to_none=True)
            pred=net(x)
            loss=F.cross_entropy(pred.permute(0,2,3,1).reshape(-1,10),y.reshape(-1),weight=weights,ignore_index=255)
            loss.backward();opt.step();sched.step()
            loss_sum+=loss.item()*len(ids)
        net.eval();cm=torch.zeros(100,dtype=torch.long)
        with torch.inference_mode():
            for ids in va.split(bs):
                truth=Y[ids];pred=net(X[ids]).argmax(1)
                valid=truth!=255
                cm+=torch.bincount((truth*10+pred)[valid],minlength=100)
        cm=cm.reshape(10,10);tp=cm.diag()
        score=(tp/(cm.sum(1)+cm.sum(0)-tp).clamp_min(1))[1:].mean().item()
        if score>best:
            best=score;torch.save(dict(state=net.state_dict(),epoch=ep+1,miou=best),root/'jigu.pt')
        vals=[ep+1,round(loss_sum/len(tr),6),round(score,6),round(time.monotonic()-start,2)]
        log.writerow(vals);out.flush();print(vals,flush=True)
