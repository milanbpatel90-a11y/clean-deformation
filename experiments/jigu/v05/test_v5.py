import json,tempfile,unittest
from pathlib import Path
import numpy as np
import hybrid_v5 as v
import hybrid_v2 as v2

class V5Tests(unittest.TestCase):
    def ring(self):
        r=np.zeros((100,120),bool);r[20:80,20:100]=True;a=np.zeros_like(r);a[25:75,25:95]=True;r&=~a;return r,a
    def test_fragment_removal(self):
        r,a=self.ring();original=r.copy();r[8:10,8:11]=True;m,info=v.repair_rim(r,a);self.assertTrue(np.array_equal(m,original));self.assertEqual(info['removed_pixels'],6);self.assertEqual(v.topology(m),(1,1))
    def test_no_synthetic_ring(self):
        r,a=self.ring();r[20:25,50:60]=False;m,info=v.repair_rim(r,a);self.assertIsNone(m)
    def test_no_aperture(self):
        r,a=self.ring();self.assertIsNone(v.repair_rim(r,None)[0])
    def test_rle(self):
        r,a=self.ring();self.assertTrue(np.array_equal(v.decode(v2.rle(r)),r));self.assertNotEqual(v2.polygon_candidate(r)['status'],'draft_polygon_only')
    def test_orientation(self):
        row={'source_path':'train/eyeglasses/1/product/ab_0.jpg','view_index':'0'};a={'view_candidate':{'candidate':'front_or_rear_like'}};view=v.catalog_view(row,a);self.assertEqual(view['candidate'],'front');self.assertFalse(view['confirmed']);self.assertIsNone(view['mirrored']);self.assertEqual(v.weak_side('lens_image_left',view),'right_lens');row['view_index']='2';self.assertEqual(v.catalog_view(row,a)['candidate'],'unknown')
    def test_folded_lens(self):
        r,a=self.ring();m,info=v.screen('lens_image_left',a,{'eyewear':a|r},{'image_left':a},{},{'catalog_prior':'folded'});self.assertIsNone(m)
    def test_class_gate(self):
        self.assertTrue(v.class_compatible('rim','left_rim'));self.assertFalse(v.class_compatible('rim','left_lens'));self.assertFalse(v.class_compatible('rim','rim'))
    def test_actual_regression(self):
        p=Path(__file__).parent/'actual_v4_regression';s=v.read(p/'summary.json');self.assertEqual(s['input_rle_exact'],473);self.assertEqual(s['images_screened'],79);self.assertEqual(s['retained_neutral_masks'],253)
        self.assertEqual(v.export_reviewed(p,'/nonexistent',p/'must_not_exist')['exported_images'],0);self.assertFalse((p/'must_not_exist').exists())
    def test_benchmark(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);r,a=self.ring();im={'id':1,'file_name':'images/test/x.jpg','height':100,'width':120,'sha256':'fixture','product_group':'heldout','split':'test','exhaustive_independent_review':True,'reviewer':'fixture'};ann={'image_id':1,'category_id':1,'segmentation':v2.rle(a)};obj={'images':[im],'categories':[{'id':1,'name':'lens'}],'annotations':[ann]};v.dump(p/'gt.json',obj);v.dump(p/'pred.json',obj);self.assertEqual(v.benchmark(p/'pred.json',p/'gt.json')['per_class']['lens']['matched_mean_iou'],1.0)
            with self.assertRaises(ValueError):v.benchmark(p/'pred.json',p/'gt.json',['heldout'])
            obj['annotations']=[];v.dump(p/'pred.json',obj);self.assertEqual(v.benchmark(p/'pred.json',p/'gt.json')['per_class']['lens']['fn'],1)
if __name__=='__main__':unittest.main(verbosity=2)
