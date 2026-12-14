import unittest,tempfile
import numpy as np
from boundary63 import new_target,metrics,import_reviews
from pathlib import Path
class Tests(unittest.TestCase):
 def test_boundary(self):
  x=np.full((100,200,3),255,np.uint8);t=np.full((100,200),255,np.uint8);t[48:52,20:180]=1;t[0:2]=0;x[48:52,20:180]=0;g=np.zeros(t.shape,bool);g[30:33,50:100]=1
  u,n=new_target(x,t,[g]);self.assertGreater(n,0);self.assertTrue(np.array_equal(t[t!=255],u[t!=255]));self.assertTrue(np.all(u[g]==255))
 def test_dark(self):
  t=np.full((100,200),255,np.uint8);t[48:52,20:180]=1;u,n=new_target(np.zeros((100,200,3),np.uint8),t,[]);self.assertEqual(n,0)
 def test_empty(self):
  z=np.zeros((20,20),bool);self.assertEqual(metrics(z,z)['iou'],1);self.assertEqual(metrics(~z,z)['boundary_f1'],0)
 def test_perfect(self):
  z=np.zeros((20,20),bool);z[5:10,5:10]=1;self.assertEqual(metrics(z,z)['boundary_f1'],1)
 def test_review_gate(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'empty.json';p.write_text('{"reviewer":"test","attestation":true,"images":{}}');self.assertRaises(AssertionError,import_reviews,'data',p,t)
if __name__=='__main__':unittest.main()
