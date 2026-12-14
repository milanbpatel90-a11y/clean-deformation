import torch
from torch import nn
import torch.nn.functional as F
names=['background','left_lens','right_lens','left_rim','right_rim','bridge','left_temple','right_temple','left_hinge','right_hinge','left_pad','right_pad']
def block(i,o,stride=1):
    return nn.Sequential(nn.Conv2d(i,o,3,stride,1,bias=False),nn.BatchNorm2d(o),nn.ReLU(True),
                         nn.Conv2d(o,o,3,1,1,bias=False),nn.BatchNorm2d(o),nn.ReLU(True))
class Jigu(nn.Module):
    def __init__(self,n=10):
        super().__init__()
        y,x=torch.meshgrid(torch.linspace(-1,1,160),torch.linspace(-1,1,320),indexing='ij')
        self.register_buffer('pos',torch.stack([x,y])[None])
        self.a=block(6,16,2)
        self.b=block(16,24,2)
        self.c=block(24,40,2)
        self.d=block(40,64,2)
        self.up3=block(104,40)
        self.up2=block(64,24)
        self.up1=block(40,24)
        self.head=nn.Sequential(nn.Conv2d(24,n*4,1),nn.PixelShuffle(2))
    def forward(self,x):
        x=(245.-x.float())/128.
        x=torch.cat((x,x.mean(1,keepdim=True).mul(6).clamp(0,1),self.pos.expand(x.shape[0],-1,-1,-1)),1)
        a=self.a(x.contiguous(memory_format=torch.channels_last))
        b=self.b(a);c=self.c(b);d=self.d(c)
        def link(a,b):
            return torch.cat((a,F.interpolate(b,scale_factor=2.,mode='nearest')),1)
        u=self.up3(link(c,d));u=self.up2(link(b,u))
        return self.head(self.up1(link(a,u)))
