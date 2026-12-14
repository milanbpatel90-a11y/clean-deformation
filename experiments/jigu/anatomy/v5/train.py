from data import *
from network import *
import random,sys
torch.manual_seed(43);torch.set_num_threads(5);rng=np.random.default_rng(43)
device=sys.argv[1] if len(sys.argv)>1 else 'cpu'
train=[]
for r in rows:
 if r['split']!='train':continue
 f=r['id']+'.png'
 m=cv2.imread(str(root/'y'/f),0)
 if (m==255).all():continue
 im=cv2.imread(str(root/'rgb'/f))[:,:,::-1]
 train.append(np.dstack([im,m]))
net=Jigu().to(device,memory_format=torch.channels_last)
opt=torch.optim.AdamW(net.parameters(),lr=.002)
schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,36,eta_min=.00015)
def augment(im):
 if rng.random()<.5:im=im[:,::-1]
 mat=cv2.getRotationMatrix2D((80,64),rng.uniform(-5,5),rng.uniform(.88,1.12))
 mat[:,2]+=rng.uniform(-7,7,2)
 x=cv2.warpAffine(im[:,:,:3],mat,(160,128),borderMode=cv2.BORDER_REPLICATE)
 y=cv2.warpAffine(im[:,:,3],mat,(160,128),flags=0,borderValue=255)
 return np.dstack([np.clip(245+rng.uniform(-7,6)+(x.astype('float32')-245)*rng.uniform(.7,1.2),0,255).astype('uint8'),y])
for epoch in range(1,37):
 losses=[]
 for ix in np.array_split(rng.permutation(len(train)),12):
  batch=torch.tensor(np.stack([augment(train[i]) for i in ix]),device=device)
  lab=batch[:,:,:,3];valid=lab!=255;target=((lab>0)&valid).float()
  logits=net(batch[:,:,:,:3].permute(0,3,1,2))
  s=logits[:,1]-logits[:,0];prob=s.sigmoid()*valid
  bce=(F.binary_cross_entropy_with_logits(s,target,reduction='none')*valid*(1+3*target)).mean()
  dice=1-(2*(prob*target).sum()+1)/(prob.sum()+target.sum()+1)
  loss=2*bce+dice
  opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
 schedule.step()
 print(epoch,np.mean(losses),flush=True)
 if epoch%6==0:torch.save(net.state_dict(),root/f'epoch{epoch}.pt')
