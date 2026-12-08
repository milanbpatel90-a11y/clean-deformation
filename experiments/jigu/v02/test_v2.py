import json, unittest
from pathlib import Path
import numpy as np
import cv2
from hybrid_v2 import *

class V2Tests(unittest.TestCase):
    def setUp(self):
        self.out=Path(__file__).parent/'v2_results'
    def test_pilot(self):
        r=json.loads((self.out/'summary.json').read_text());self.assertEqual(r['images_completed'],10);self.assertEqual(r['images_failed'],0);self.assertEqual(r['verified_annotations'],0);self.assertEqual(r['training_labels_exported'],0)
        self.assertEqual(r['candidate_masks'],46);self.assertEqual(r['lens_pair'],4);self.assertEqual(r['centerlines'],9)
    def read(self,prefix):return json.loads(next(self.out.glob(prefix+'*/annotations.json')).read_text())
    def test_browline_leak(self):
        j=self.read('842a'); self.assertFalse(any(o['component'].startswith('lens_') for o in j['objects']));self.assertEqual(sum('lens_outside_silhouette' in x['reasons'] for x in j['rejected']),2)
    def test_overlap_conflict(self):
        j=self.read('c602');self.assertGreater(j['diagnostics']['temple_candidate_0__temple_candidate_1']['iou'],.4);self.assertFalse(any(o['component'].startswith('temple_') for o in j['objects']))
    def test_valid_pair(self):
        j=self.read('cc48');self.assertEqual(j['measurements']['projected_interlens_gap_px'],265);self.assertEqual(j['measurements']['lens_image_left']['projected_width_px'],792);self.assertIsNone(j['physical_measurements_mm'])
    def test_all_output_masks(self):
        count=0
        for f in self.out.glob('*/annotations.json'):
            j=json.loads(f.read_text());self.assertIsNone(j['physical_measurements_mm']);self.assertIsNone(j['optional_projected_mm_estimates']); self.assertEqual(j['status'],'candidate_only_not_training_ready')
            masks={o['component']:read_mask(f.parent/o['mask_file']) for o in j['objects']};whole=masks['eyewear']
            for o in j['objects']:
                m=masks[o['component']];count+=1;self.assertEqual(m.shape,whole.shape);self.assertEqual(sum(o['rle']['counts']),m.size);self.assertEqual(sum(o['rle']['counts'][1::2]),area(m));self.assertEqual(o['area_px'],area(m))
                if o['component'].startswith('lens_'):self.assertLessEqual(1-inside(m,whole),.05);self.assertFalse(border(m))
                if o['polygon_candidate']['status']=='draft_polygon_only':self.assertGreaterEqual(o['polygon_candidate']['raster_iou'],.98)
            temples=[m for k,m in masks.items() if k.startswith('temple_')]
            for i,a in enumerate(temples):
                for b in temples[i+1:]: self.assertLessEqual(iou(a,b),.2);self.assertLessEqual(max(inside(a,b),inside(b,a)),.35)
        self.assertEqual(count,46)
    def test_straight_centerline(self):
        m=np.zeros((80,200),np.uint8);cv2.line(m,(20,40),(180,40),1,7);r=centerline(m>0);self.assertEqual(r['status'],'projected_centerline_candidate');self.assertAlmostEqual(r['length_px'],160,delta=8)
    def test_holes_preserved(self):
        m=np.zeros((80,80),np.uint8);cv2.circle(m,(40,40),25,1,3);self.assertEqual(polygon_candidate(m>0)['status'],'not_representable_as_single_polygon');self.assertEqual(len(holes(m>0)),1)
    def test_calibration_gate(self):
        m={'lens_image_left':{'projected_width_px':100,'projected_height_px':80},'projected_interlens_gap_px':20};c={'reference_px':200,'reference_mm':100,'confirmed_rectified_coplanar':True,'reference_description':'synthetic scale'};self.assertIsNone(projected_mm(m,'side_or_oblique_unverified',c));self.assertIsNone(projected_mm(m,'front_like_unverified',{}));self.assertEqual(projected_mm(m,'front_like_unverified',c)['lens_image_left']['projected_width_mm'],50)
    def test_nonfront_overlap_rejection(self):
        whole=np.zeros((100,200),bool);whole[10:90,10:190]=True;a=np.zeros_like(whole);a[20:35,20:160]=True;b=np.zeros_like(whole);b[25:40,25:170]=True
        r=solve({'eyewear':whole,'temple_candidate_0':a,'temple_candidate_1':b},{})
        self.assertFalse(any(k.startswith('temple_') for k in r['accepted']));self.assertTrue(any('ambiguous_overlapping_temple_candidates' in x['reasons'] for x in r['rejected']))
if __name__=='__main__':unittest.main(verbosity=2)
