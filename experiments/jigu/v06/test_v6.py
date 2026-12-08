import tempfile, unittest
from pathlib import Path
import numpy as np, torch
from PIL import Image
import temple_model as m
from prepare import weak_target
class Tests(unittest.TestCase):
 def test_unknown_gradient(self):
  z=torch.zeros((1,1,3),requires_grad=True);m.partial_loss(z,torch.tensor([[[1,0,255]]])).backward();self.assertEqual(z.grad[0,0,2].item(),0);self.assertLess(z.grad[0,0,0],0);self.assertGreater(z.grad[0,0,1],0)
 def test_weak_target(self):
  im=np.full((100,200,3),255,np.uint8);im[30:70,50:150]=0;p=np.zeros((100,200),bool);p[40:50,70:90]=1;t=weak_target(im,p);self.assertTrue((t[p]==1).all());self.assertEqual(t[55,80],255);self.assertEqual(t[0,0],0)
 def test_letterbox(self):
  a,g=m.letterbox(Image.new('L',(200,100),1),64,True);self.assertEqual(g,(0,16,64,32,200,100));self.assertTrue((a[:16]==255).all())
 def test_data(self): self.assertEqual(len(m.check_data(Path(__file__).parent/'data')),77)
 def test_shape(self): self.assertEqual(m.TempleUNet()(torch.zeros(1,3,64,64)).shape,(1,64,64))
 def test_blocked_benchmark(self):
  with tempfile.TemporaryDirectory() as d:self.assertEqual(m.benchmark(Path(__file__).parent/'data','missing.pt',d)['status'],'blocked_pending_independent_ground_truth')
if __name__=='__main__':torch.set_num_threads(2);unittest.main()
