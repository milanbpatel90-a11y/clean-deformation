from data import *
import torch,json
torch.set_num_threads(1)
def decode(prob,threshold,rgb,barrier):
 if barrier:
  # Only exposed pad material between rims. Stop at dark rim or opaque lens.
  lum=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
  left=np.minimum.accumulate(lum[:,79::-1],axis=1)[:,::-1]
  right=np.minimum.accumulate(lum[:,80:],axis=1)
  visible=(np.hstack([left,right])>barrier)&(lum<244)
  prob=prob*visible
 out=np.zeros(prob.shape,np.uint8)
 for label,sl in [(11,slice(0,80)),(10,slice(80,160))]:
  _,cc,stats,_=cv2.connectedComponentsWithStats((prob[:,sl]>=threshold).astype('uint8'))
  valid=np.flatnonzero(stats[:,4]>=18)
  out[:,sl][np.isin(cc,valid[valid>0])]=label
 return out
def tensor(rgb):
 return torch.from_numpy(rgb[:,:,::-1].copy()).permute(2,0,1)[None]
@torch.inference_mode()
def probs(net,x):
 s=net(x).softmax(1)[:,1]
 return ((s+net(x.flip(3)).softmax(1)[:,1].flip(2))*.5).numpy()
class Segmenter:
 def __init__(self):
  self.base=torch.jit.load(str(root/'Jigu-CPU.torchscript'),map_location='cpu').eval()
  self.pad=torch.jit.load(str(root/'pads.torchscript'),map_location='cpu').eval()
  cfg=json.loads((root/'metrics.json').read_text());self.t=cfg['threshold'];self.barrier=cfg['barrier']
 @torch.inference_mode()
 def segment(self,image,*,confirmed_front=False):
  if not confirmed_front or image is None or image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8 or abs(image.shape[1]/image.shape[0]-2)>.08:
   raise ValueError('Expected confirmed, unmirrored, centered 2:1 catalog front BGR photo')
  raw=self.base(tensor(cv2.resize(image,(320,160),interpolation=cv2.INTER_AREA)))
  out=cv2.resize(raw.argmax(1)[0].numpy().astype('uint8'),image.shape[1::-1],interpolation=cv2.INTER_NEAREST_EXACT)
  rgb=down(image)
  labels=decode(probs(self.pad,tensor(rgb))[0],self.t,rgb[:,:,::-1],self.barrier)
  region=crop(out)
  pads=cv2.resize(labels,region.shape[1::-1],interpolation=cv2.INTER_NEAREST_EXACT)
  region[pads>0]=pads[pads>0]
  return dict(indexed=out,left_pad=out==10,right_pad=out==11,requires_image_review=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser()
 p.add_argument('image');p.add_argument('output');p.add_argument('--confirmed-front',action='store_true',required=True)
 a=p.parse_args();result=Segmenter().segment(cv2.imread(a.image),confirmed_front=a.confirmed_front)
 if not a.output.lower().endswith('.png'):p.error('use PNG')
 with open(a.output,'xb') as f:f.write(cv2.imencode('.png',result['indexed'])[1])
