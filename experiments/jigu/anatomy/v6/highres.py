"""Optional experiment on original source photos. Uses the same provisional targets."""
from core import *
import torch,sys
from torch import nn
import torch.nn.functional as F
torch.manual_seed(12)
torch.set_num_threads(2)
smoke='--smoke' in sys.argv
device='cpu' if smoke else 'cuda'
src=Path(sys.argv[1])
class UNet(nn.Module):
 def __init__(self):
  super().__init__()
  def block(i,o):return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.Conv2d(o,o,3,padding=1),nn.ReLU())
  self.first=block(6,16);self.next=block(16,32);self.bottom=block(32,64)
  self.up=block(96,32);self.last=nn.Sequential(block(48,16),nn.Conv2d(16,1,1))
 def forward(self,x):
  a=self.first(x);b=self.next(F.max_pool2d(a,2));z=self.bottom(F.max_pool2d(b,2))
  u=self.up(torch.cat([b,F.interpolate(z,scale_factor=2)],1))
  return self.last(torch.cat([a,F.interpolate(u,scale_factor=2)],1))[:,0]
def data(split):
 for r in rows:
  if r['split']!=split:continue
  k=r['id'];v=int(r['view']);y=c.imread(str(root/'labels'/(k+'.png')),0)
  if (y==255).all():continue
  p=src/(k+'.jpg');assert hashlib.sha256(p.read_bytes()).hexdigest()==r['source_sha256']
  x=c.resize(roi(c.imread(str(p)),v),(400,320),interpolation=c.INTER_AREA)
  z=np.zeros_like(x);z[:,:,v-1]=255
  yield torch.tensor(np.dstack((x,z))).permute(2,0,1).float()/255,torch.tensor(c.resize(y,(400,320),interpolation=c.INTER_NEAREST_EXACT))
  if smoke:return
net=UNet().to(device)
opt=torch.optim.AdamW(net.parameters(),lr=.001)
sets={s:torch.utils.data.DataLoader(list(data(s)),batch_size=6,shuffle=s=='train') for s in ['train','val']}
best=-1
for epoch in range(1 if smoke else 30):
 for s,loader in sets.items():
  train=s=='train';net.train(train);I=U=0
  with torch.set_grad_enabled(train):
   for x,y in loader:
    x=x.to(device);y=y.to(device);ok=y!=255;t=(y>0)&ok
    l=net(x);p=l.sigmoid()*ok
    loss=F.binary_cross_entropy_with_logits(l[ok],t[ok].float())+1-(2*(p*t).sum()+1)/(p.sum()+t.sum()+1)
    if train:opt.zero_grad();loss.backward();opt.step()
    I+=int(((p>.5)&t).sum());U+=int(((p>.5)|t).sum())
  if not train:
   score=I/max(U,1);print(epoch+1,score)
   if not smoke and score>best:torch.save(net.state_dict(),'candidate.pt');best=score
