import json, hashlib
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import hybrid_v4 as v
from PIL import Image

def row(i,sku='pl7820',group='eyeglasses:1',split='train',kind='product'):
    return dict(image=f'images/{split}/id{i}.jpg',source_path=f'train/eyeglasses/1/{kind}/{sku}_{i}.jpg',product_id=group,category='eyeglasses',split=split,sha256=f'hash{i}')

def test_group_separation():
    a=[row(i) for i in range(5)]+[row(i,'pl7821') for i in range(5,9)]
    df,s=v.select_pilot(pd.DataFrame(a));assert s['selected_groups']==2 and s['selected_images']==9
    assert set(df.groupby('candidate_group').size())=={4,5}

def test_split_leakage_and_review():
    a=[row(i) for i in range(4)]+[row(8,split='test')]+[row(9,group='other',kind='review')]
    df,s=v.select_pilot(pd.DataFrame(a));assert df.empty and s['selected_images']==0

def test_exact_duplicate_hash():
    a=[row(i) for i in range(4)];a[1]['sha256']=a[0]['sha256'];df,s=v.select_pilot(pd.DataFrame(a));assert len(df)==2

def test_no_invented_views():
    m=np.zeros((100,200),bool);m[20:80,20:180]=True
    assert v.view_candidate({'eyewear':m})['candidate']=='unknown'
    l=np.zeros_like(m);r=l.copy();l[30:70,30:80]=True;r[30:70,120:170]=True
    x=v.view_candidate({'eyewear':m,'lens_image_left':l,'lens_image_right':r});assert x['candidate']=='front_or_rear_like' and not x['confirmed']

def test_small_part_gate():
    w=np.zeros((100,200),bool);w[20:80,20:180]=True
    m=np.zeros_like(w);m[40:45,38:43]=True
    assert v.small_gate(m,w,[40,42],'hinge')[0]
    assert not v.small_gate(w,w,[40,42],'hinge')[0]
    assert not v.small_gate(m,w,[150,50],'hinge')[0]

def obs(name,x,confirmed=True,view='front'):
    side='image_left' if view=='front' else 'image_right'
    return dict(image=name,identity_confirmed=confirmed,orientation={'view':view,'mirrored':False,'evidence':'fixture'},projected_mm={side:{'projected_width_mm':x}})

def test_metric_fusion():
    assert not v.fuse_group([obs('a',50)])['projected_consensus']
    assert not v.fuse_group([obs('a',50,False),obs('b',50,False)])['projected_consensus']
    x=v.fuse_group([obs('a',50),obs('b',50.4,view='rear')]);assert abs(x['projected_consensus']['right_lens_projected_width_mm']['median_mm']-50.2)<1e-8
    assert x['physical_3d_measurements_mm'] is None
    assert v.fuse_group([obs('a',50),obs('b',54)])['conflicts']

def test_actual_regression():
    s=json.loads(Path('offline_regression/summary.json').read_text());assert s['images']==10 and s['exact_rle_roundtrips']==46 and s['groups_with_multiple_images']==0
    assert sum(s['view_candidates'].values())==10 and s['verified_annotations']==0

def test_native_shape():
    class A:
        def cpu(self):return self
        def numpy(self):return np.ones((1,10,10))
    class P:
        def __call__(self,**kw):return [type('R',(),{'masks':type('M',(),{'data':A()})()})()]
    import pytest
    with pytest.raises(ValueError):v.infer_masks(P(),'x','lens',(20,20))

def test_mock_inference_full_run(tmp_path):
    root=tmp_path/'data'; (root/'images/train').mkdir(parents=True); p=root/'images/train/id1.jpg'; Image.new('RGB',(240,140),'white').save(p)
    # Full lens apertures and structural frame; fake predictor exercises glue, not model accuracy.
    l=np.zeros((140,240),np.uint8);r=l.copy();cv2.ellipse(l,(72,70),(37,31),0,0,360,1,-1);cv2.ellipse(r,(168,70),(37,31),0,0,360,1,-1)
    lens=(l|r).astype(bool);fr=cv2.dilate((l|r),np.ones((7,7),np.uint8)).astype(bool)&~lens;fr[68:72,108:132]=True;whole=fr|lens
    d=root/'draft_masks/id1';d.mkdir(parents=True);Image.fromarray(lens.astype('uint8')*255).save(d/'lenses.png');Image.fromarray(np.zeros_like(l)).save(d/'legs.png');Image.fromarray(fr.astype('uint8')*255).save(d/'frames.png')
    class A:
        def __init__(self,a):self.a=a
        def cpu(self):return self
        def numpy(self):return self.a
    class P:
        def set_image(self,p):pass
        def __call__(self,text):
            prompt=text[0];ms={'pair of glasses':[whole],'eyeglass frame':[fr],'lens of glasses':[l,r]}.get(prompt,[])
            return [type('R',(),{'masks':type('M',(),{'data':A(np.asarray(ms))})() if ms else None})()]
    rr=row(1);rr['sha256']=hashlib.sha256(p.read_bytes()).hexdigest();rr['candidate_group']='fixture';df=pd.DataFrame([rr]);o=tmp_path/'out';s=v.run(root,df,P(),o,local=False)
    assert s['images_completed']==1 and s['candidate_masks']>=3 and s['verified_annotations']==0
    assert s==v.run(root,df,P(),o,local=False)
    import pytest
    with pytest.raises(ValueError):v.run(root,df,P(),o,local=True)
