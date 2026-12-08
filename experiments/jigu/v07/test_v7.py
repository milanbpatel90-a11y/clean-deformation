import unittest, numpy as np, cv2
from engine import route,solve,path_geometry,fuse_product,lens_pair
class TestV7(unittest.TestCase):
 def setUp(self):
  self.rgb=np.full((200,400,3),245,np.uint8);self.e=np.zeros((200,400),bool)
 def test_unknown(self):self.assertEqual(solve(self.rgb,{'view':'unknown'},self.e,self.e,self.e)[0],{})
 def test_folded(self):self.assertEqual(solve(self.rgb,{'view':'folded'},self.e,self.e,self.e)[1],{})
 def test_pair(self):
  a=self.e.copy();a[60:140,40:140]=True;a[60:140,240:340]=True;f=self.e.copy();f[50:150,30:150]=True;f[50:150,230:350]=True;f &=~a;f[75:85,150:230]=True
  m,g,flags=solve(self.rgb,{'view':'front'},f,a,self.e);self.assertEqual(g['front_projected']['interlens_gap_px'],100);self.assertTrue(np.all(m['rim_image_left']<=f));self.assertIsNone(g['front_projected']['physical_mm'])
 def test_path(self):
  a=self.e.astype('uint8');cv2.line(a,(40,100),(340,100),1,7);g,r=path_geometry(a>0);self.assertIsNotNone(g,r);self.assertGreater(g['projected_centerline_length_px'],280);self.assertIsNone(g['physical_length_mm'])
 def test_branch(self):
  a=self.e.astype('uint8');cv2.line(a,(40,100),(340,100),1,7);cv2.line(a,(190,100),(190,20),1,7);self.assertIsNone(path_geometry(a>0)[0])
 def test_no_added_pixels(self):
  a=self.e.astype('uint8');cv2.line(a,(40,100),(340,100),1,7);a=a>0;m,g,f=solve(self.rgb,{'view':'side'},self.e,self.e,a,np.ones(a.shape));self.assertTrue(np.all(m['temple_visible_union']<=a))
 def test_disagreement(self):self.assertEqual(solve(self.rgb,{'view':'side'},self.e,self.e,~self.e,np.zeros(self.e.shape))[0],{})
 def test_release(self):self.assertFalse(fuse_product([])['glb_export_allowed'])
 def test_manual_override(self):self.assertEqual(route(self.rgb,None,'side')['source'],'user_declared_not_pose_verified')
if __name__=='__main__':unittest.main()
