from prepare import *
from adapter import install, torch
from types import SimpleNamespace
from backend.measurement.extractor import MeasurementExtractor
from backend.segmentation.segmenter import GlassesSegmenter
from backend.measurement.calibration import front_pixel_spans
torch.set_num_threads(4)
from collections import Counter
with ZipFile(sys.argv[1]) as z:
    fronts=[cv2.imdecode(np.frombuffer(z.read('images/'+r['id']+'.jpg'),np.uint8),1) for r in rows if r['split']=='test' and r['view']=='0']
s=install(SimpleNamespace(segmenter=GlassesSegmenter()),fronts).segmenter
del fronts
assert s.segment(np.full((300,300,3),255,np.uint8))['jigu_rejection']
assert s.segment(np.full((300,600,3),245,np.uint8))['jigu_rejection']
hits=Counter()
with ZipFile(sys.argv[1]) as z:
    for r in rows:
        if r['split']!='test':continue
        image=cv2.imdecode(np.frombuffer(z.read('images/'+r['id']+'.jpg'),np.uint8),1)
        result=s.segment(image)
        assert result['front'].shape==image.shape[:2] and result['requires_image_review']
        if 'jigu_rejection' in result:
            hits[(r['view'],'fallback')]+=1
            continue
        assert front_pixel_spans(result['front'],result['components'])
        measured,_=MeasurementExtractor().extract_from_images(image,mask=result['front'],components=result['components'],component_detections=result['component_detections'])
        assert measured.lens_width>0 and measured.bridge_width>0
        hits[(r['view'],'projected')]+=1
print(hits)
