import unittest,tempfile
from pathlib import Path
import numpy as np,torch
from PIL import Image
from teacher62 import fuse,paired_lenses,valid_inputs
from model62 import loss62,refine,TransferTemple,independent_benchmark
from temple_model import read_csv,letterbox
class Tests(unittest.TestCase):
    def test_inputs(self):self.assertEqual(len(valid_inputs('data62')),109)
    def test_ignore_gradient(self):
        z=torch.zeros((1,2,4),requires_grad=True);t=torch.tensor([[[1,0,2,255],[255,1,2,0]]]);loss62(z,t).backward();self.assertTrue(torch.all(z.grad[t==255]==0));self.assertTrue(torch.all(z.grad[t==1]<0));self.assertTrue(torch.all(z.grad[t==2]>0))
    def fixture(self):
        shape=(200,400);rgb=np.full((*shape,3),230,np.uint8);old=np.full(shape,255,np.uint8);old[5:20]=0;legs=np.zeros(shape,bool);legs[40:60,140:350]=True;old[legs]=1;lens=np.zeros(shape,bool);lens[75:145,40:150]=True;lens[75:145,220:330]=True;rgb[lens]=40;frame=np.zeros(shape,bool);frame[65:155,30:160]=True;frame[65:155,210:340]=True;return rgb,old,frame,legs,lens
    def test_lens_exclusion_and_positive(self):
        rgb,old,f,l,n=self.fixture();t,i=fuse(rgb,old,f,l,n,f,None,None,None,'sunglasses','1');self.assertGreater(i['lens_negative'],0);self.assertTrue(np.all(t[old==0]==0));self.assertTrue(np.all(t[l]==1));self.assertFalse(((t==2)&l).any());self.assertTrue((t==255).any())
    def test_front_not_blanket_negative(self):
        rgb,old,f,l,n=self.fixture();old[:]=255;t,i=fuse(rgb,old,f,l,n,f,None,None,None,'sunglasses','0');self.assertTrue(i['paired_frontal_lenses']);self.assertFalse((t==1).any());self.assertTrue(np.all(t[l]==255));self.assertTrue((t==255).any())
    def test_missing_teacher(self):
        rgb,old,f,l,n=self.fixture();t,i=fuse(rgb,old,f,None,n,f,None,None,None,'eyeglasses','1');self.assertTrue(np.all(t==255));self.assertEqual(i['status'],'missing_teacher')
    def test_refine_no_added_pixels(self):
        rng=np.random.default_rng(3);p=rng.random((80,160)).astype('float32');rgb=rng.integers(0,256,(80,160,3),dtype='uint8');m=refine(p,rgb);self.assertFalse((m&~(p>=.5)).any());self.assertTrue(m[p>=.7].all())
    def test_forward(self):
        m=TransferTemple(False).eval();self.assertEqual(tuple(m(torch.zeros(2,3,128,128)).shape),(2,128,128))
    def test_benchmark_gate(self):
        with tempfile.TemporaryDirectory() as d:self.assertEqual(independent_benchmark('data62',d,'cpu')['status'],'blocked_pending_independent_ground_truth')
    def test_offline_targets(self):
        for r in read_csv('offline/training62.csv'):
            a,_=letterbox(Image.open(Path('offline')/r['target62']),640,True);self.assertTrue(((a==1)|(a==2)).any());self.assertTrue(set(np.unique(a))<={0,1,2,255})
if __name__=='__main__':unittest.main(verbosity=2)
