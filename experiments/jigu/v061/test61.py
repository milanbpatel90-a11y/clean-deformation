import unittest, tempfile, json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import correction_model as v
from build61 import hard_candidate
class Tests(unittest.TestCase):
 def test_unknown_gradient(self):
  z=torch.zeros((1,2,2),requires_grad=True);t=torch.tensor([[[0,1],[2,255]]]);v.correction_loss(z,t,torch.ones(1)).backward();self.assertEqual(z.grad[0,1,1].item(),0);self.assertGreater(z.grad[0,1,0].item(),0);self.assertLess(z.grad[0,0,1].item(),0)
 def test_source_weight(self):
  z=torch.zeros((1,1,1));t=torch.full((1,1,1),2);self.assertAlmostEqual(v.correction_loss(z,t,torch.tensor([.5])).item(),.5*v.correction_loss(z,t,torch.ones(1)).item())
 def test_margin_and_only_unknown(self):
  t=np.full((100,100),255,np.uint8);t[40:60,40:60]=1;t[:10]=0;h=hard_candidate(t,np.ones_like(t,bool));self.assertFalse(h[35:65,35:65].any());self.assertFalse(h[:10].any());self.assertTrue(h.any())
 def test_actual_data(self):
  rows=v.check_data('data61');self.assertEqual(len(rows),77)
  for r in rows:
   old=np.array(Image.open(Path('data6')/r['target']));new=np.array(Image.open(Path('data61')/r['target']));self.assertTrue(np.array_equal(old==1,new==1));self.assertTrue(np.array_equal(old==0,new==0));self.assertTrue(np.all(old[new==2]==255))
 def test_benchmark_gate(self):
  with tempfile.TemporaryDirectory() as d:self.assertEqual(len(v.benchmark('data61','unused',d,'cpu')['pending_images']),40)
 def test_forward(self):
  self.assertEqual(tuple(v.TempleUNet()(torch.zeros(1,3,64,64)).shape),(1,64,64))
 def test_counts(self):
  t=np.array([[1,2],[0,255]]);p=np.ones((2,2),bool);self.assertEqual(v.aggregate([v.counts(p,t)])['hard_negative_positive_rate'],1)
if __name__=='__main__':unittest.main()
