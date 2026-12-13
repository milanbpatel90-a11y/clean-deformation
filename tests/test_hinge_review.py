import numpy as np
import pytest
import torch
from backend.segmentation.hinge_review import classify,HingeReview
from backend.pipeline.deformation_pipeline import DeformationPipeline
from backend.fusion.measurement_fuser import MeasurementFuser
from backend.models import Measurements
from scripts.replacement_frames import build,verify_mounts,T
from types import SimpleNamespace
import json

def test_thresholds():
    logits=torch.zeros((1,10,1,4))
    logits[:,3]=2
    logits[:,8,0,:2]=torch.tensor([2.5,2.51])
    logits[:,9,0,2:]=torch.tensor([3.,3.01])
    assert classify(logits).flatten().tolist()==[3,8,3,9]
    logits[0,0,0,0]=torch.nan
    with pytest.raises(ValueError): classify(logits)

def test_checkpoint_identity(tmp_path):
    f=tmp_path/'unknown'
    f.write_bytes(b'unknown')
    with pytest.raises(ValueError):HingeReview(f)

def test_registration():
    name="rectangle_plastic"
    d=SimpleNamespace(**json.loads((T/(name+'.json')).read_text())['dimensions'])
    s=build(name,d)[0]
    for m in s.geometry.values():m.apply_scale(1000)
    assert verify_mounts(s)['hinge_spacing_mm']==pytest.approx(d.frame_width-1.64)
    s.geometry['RightTemple'].apply_translation([.2,0,0])
    with pytest.raises(ValueError,match='Stale'):verify_mounts(s)

def test_no_bad_roles():
    with pytest.raises(ValueError,match='role'):
        DeformationPipeline().run_from_multiple_images(['a','b'],view_roles=['folded','front','side'])

def test_side_evidence():
    d=json.loads((T/'acetate_black.json').read_text())['dimensions']
    front=Measurements(**d)
    side=front.model_copy(update={'measurement_evidence':{'temple_length':{'source':'estimated_from_side'}}})
    fused=MeasurementFuser().fuse([('front',front),('side',side)])
    assert fused.measurement_evidence['temple_length']['source']=='estimated_from_side'
    assert front.measurement_evidence.get('temple_length',{}).get('source')!='estimated_from_side'

def test_original_impossible_width():
    name='rectangle_metal'
    d=SimpleNamespace(**json.loads((T/(name+'.json')).read_text())['dimensions'])
    with pytest.raises(ValueError,match='too narrow'):build(name,d)
    d.frame_width=126
    s=build(name,d)[0]
    for m in s.geometry.values():m.apply_scale(1000)
    assert verify_mounts(s)['hinge_spacing_mm']==pytest.approx(124.36)
