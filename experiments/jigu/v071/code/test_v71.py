import unittest,numpy as np,cv2
import engine71 as e
class Tests(unittest.TestCase):
    def setup_masks(self,mirror=False):
        s=(240,480);frame=np.zeros(s,np.uint8);lens=frame.copy();arms=frame.copy();cv2.ellipse(frame,(65,115),(20,75),0,0,360,1,8);cv2.line(arms,(65,70),(370,70),1,11);cv2.line(arms,(370,70),(440,120),1,11);cv2.line(arms,(65,120),(350,120),1,11);cv2.line(arms,(350,120),(420,175),1,11);mask=frame|arms
        if mirror:frame,lens,arms,mask=[m[:,::-1].copy() for m in [frame,lens,arms,mask]]
        return [m>0 for m in [frame,lens,arms,mask]]
    def test_individual_paths(self):
        f,l,a,s=self.setup_masks();an=e.side_anchor(f,l,a);self.assertIsNotNone(an);work,g,regions,flags=e.paths(s,an,a);self.assertEqual(len(g),2,flags);self.assertFalse((work&~s).any());self.assertFalse((regions['temple_region_1']&regions['temple_region_2']).any());self.assertTrue(all(v['physical_length_mm'] is None and v['hinge_endpoint_candidate_xy'] is None for v in g.values()))
    def test_mirror(self):
        f,l,a,s=self.setup_masks(True);an=e.side_anchor(f,l,a);self.assertEqual(an['front_image_side'],'image_right');self.assertEqual(len(e.paths(s,an,a)[1]),2)
    def test_merge_reject(self):
        f,l,a,s=self.setup_masks();s=s.astype('uint8');cv2.line(s,(200,70),(200,120),1,12);s=s>0;self.assertEqual(len(e.paths(s,e.side_anchor(f,l,a),a)[1]),0)
    def test_no_anchor(self):
        f,l,a,s=self.setup_masks();f[:]=False;self.assertIsNone(e.side_anchor(f,l,a));m,g,flags,d=e.infer(np.zeros((*s.shape,3),np.uint8),{'view':'side'},f,l,a,s);self.assertEqual(g,{});self.assertTrue(np.array_equal(m['temple_visible_union'],s))
    def test_side_uses_student(self):
        f,l,a,s=self.setup_masks();m,g,flags,d=e.infer(np.zeros((*s.shape,3),np.uint8),{'view':'side'},f,l,a,s);self.assertTrue(np.array_equal(m['temple_visible_union'],s));self.assertEqual(d['selected_source'],'v63_refined_side')
    def test_folded_no_measurement(self):
        f,l,a,s=self.setup_masks();m,g,flags,d=e.infer(np.zeros((*s.shape,3),np.uint8),{'view':'folded'},f,l,a,s);self.assertEqual(g,{});self.assertIn('side_like_geometry_conflicts_with_route_review',flags)
    def test_product_release_block(self):
        p=e.product([]);self.assertFalse(p['glb_export_allowed']);self.assertFalse(p['production_ready']);self.assertIsNone(p['physical_mm'])
    def test_oblique_missing(self):
        f,l,a,s=self.setup_masks();m,g,flags,d=e.infer(np.zeros((*s.shape,3),np.uint8),{'view':'oblique'},f,l,a,s);self.assertEqual(m,{})
if __name__=='__main__':unittest.main(verbosity=2)
