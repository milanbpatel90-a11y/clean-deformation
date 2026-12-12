from pathlib import Path
import json
import numpy as np
import pandas as pd
import cv2
import hybrid_v3 as v
BASE=Path(__file__).parent
OUT=BASE/'v3_results_final';INP=BASE/'v2_input'
def test_orientation_mapping():
    f={'orientation_confirmed':True,'orientation_evidence':'known camera orientation','view':'front','mirrored':False}
    assert v.side_label('image_left',v.orientation(f))=='right'
    assert v.side_label('image_left',v.orientation({**f,'view':'rear'}))=='left'
    assert v.side_label('image_left',v.orientation({**f,'mirrored':True}))=='left'
    assert v.side_label('image_left',v.orientation({**f,'view':'left_side'})) is None
    assert v.orientation({**f,'orientation_evidence':''}) is None
    assert v.orientation({**f,'mirrored':''}) is None

def test_calibration_gate():
    m={'orientation_confirmed':True,'orientation_evidence':'measured setup','view':'front','mirrored':False,'confirmed_rectified_coplanar':True,'reference_description':'ruler','reference_px':100,'reference_mm':50}
    assert v.scale(m,v.orientation(m))==.5
    assert v.scale({**m,'confirmed_rectified_coplanar':False},v.orientation(m)) is None
    assert v.scale({**m,'reference_mm':float('nan')},v.orientation(m)) is None
    assert v.scale(m,None) is None

def test_synthetic_ring():
    whole=np.zeros((120,220),bool);whole[20:100,20:200]=True
    rim=np.zeros_like(whole);rim[35:85,35:95]=True;rim[40:80,40:90]=False
    seed=np.zeros_like(whole);seed[40:80,40:90]=True
    ap,info=v.aperture_solver(seed,rim,whole)
    assert info['status']=='closed_frame_aperture_candidate' and np.array_equal(ap,seed)
    assert v.rim_topology(rim,ap)['status']=='closed_ring_geometry_candidate'
    broken=rim.copy();broken[35:40,60:65]=False
    assert v.rim_topology(broken,ap)['status']=='open_or_unverified_rim'

def test_interior_hypothesis_separate():
    whole=np.zeros((120,220),bool);whole[20:100,20:200]=True
    seed=np.zeros_like(whole);seed[40:80,40:90]=True;seed[50:54,50:54]=False;before=seed.copy()
    ap,info=v.aperture_solver(seed,None,whole)
    assert info['status']=='bounded_interior_fill_hypothesis'
    assert np.array_equal(before,seed) and ap.sum()>seed.sum()

def test_ambiguous_endpoint():
    whole=np.zeros((100,200),bool);whole[10:90,10:190]=True
    cl={'status':'projected_centerline_candidate','endpoints_xy_px':[[30,30],[160,30]]}
    assert v.anchors(cl,None,np.zeros_like(whole),whole)['status']=='no_frame_evidence'

def test_real_regression():
    s=json.loads((OUT/'summary.json').read_text());assert s['images_completed']==10 and s['images_failed']==0
    assert s['candidate_masks']==46 and s['closed_apertures']==5 and s['closed_rims']==5 and s['filled_hypotheses']==1
    assert s['side_specific_candidates']==0 and s['verified_annotations']==0 and s['training_labels_exported']==0
    assert s['hinge_candidates']==3 and s['centerlines']==9

def test_masks_exact_and_rle_roundtrip():
    for p in OUT.glob('*/annotations.json'):
        a=json.loads(p.read_text());assert a['physical_measurements_mm'] is None
        for o in a['objects']:
            m=v.read_mask(p.parent/o['mask_file']);old=v.read_mask(INP/p.parent.name/o['mask_file']);assert np.array_equal(m,old)
            r=o['rle'];counts=r['counts'];dec=np.repeat(np.arange(len(counts))%2,counts).reshape(r['size'],order='F');assert np.array_equal(dec,m)
        for ap in a['apertures'].values():assert ap['not_visible_mask']

def test_no_leakage_resurrection():
    p=next(OUT.glob('842a6562*/annotations.json'));a=json.loads(p.read_text());assert not any(o['component'].startswith('lens') for o in a['objects'])
    p=next(OUT.glob('c6025e93*/annotations.json'));a=json.loads(p.read_text());assert not any(o['component'].startswith('temple') for o in a['objects'])

def test_draft_export():
    coco=json.loads((OUT/'draft_neutral_coco_rle.json').read_text());assert len(coco['annotations'])==46 and len(coco['images'])==10
    assert all(a['status']=='draft_not_training_ground_truth' for a in coco['annotations']);assert not list(OUT.rglob('*.txt'))
    assert not any('geometry_aperture' in c['name'] for c in coco['categories'])
