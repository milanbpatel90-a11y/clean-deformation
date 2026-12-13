"""Offline full-path trial. Ground truth never enters inference."""
import csv,hashlib,json,sys
from pathlib import Path
import cv2,torch
from backend.pipeline.deformation_pipeline import DeformationPipeline
from backend.segmentation.hinge_review import HingeReview, MODEL_SHA
from backend.measurement.calibration import FIELDS
def run(model,manifest,out,mode="recorded"):
    if mode not in ("recorded","automatic"):raise ValueError("Invalid role mode")
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    pipeline=DeformationPipeline()
    segmenter=pipeline.segmenter=HingeReview(model)
    out.mkdir(parents=True,exist_ok=False)
    trials=[]
    for j,row in enumerate(csv.DictReader(manifest.open(encoding='utf-8-sig'))):
        keys=[k for k in ('front','angled','side','folded','extra') if row.get(k)]
        paths=[manifest.parent/row[k] for k in keys]
        roles=[{'angled':'perspective','extra':'top'}.get(k,k) for k in keys] if mode=='recorded' else None
        hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
        if len(set(hashes))!=len(paths) or len(paths)<4:raise ValueError('Need 4–5 distinct photographs')
        trial=dict(product=row['product'],hashes=hashes,model=MODEL_SHA,generated=False)
        def record(m,views):
            trial.update(views=views,estimates={k:m[k] for k in FIELDS},evidence=m['measurement_evidence'])
        segmenter.observations=[]
        target=out/f'{j}.glb'
        try:
            pipeline.run_from_multiple_images(paths,output_path=target,review_observer=record,view_roles=roles)
            trial.update(generated=True,glb_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        except ValueError as exc:
            trial['reason']=str(exc)
        trial['hinge_pixels']=segmenter.observations
        trials.append(trial)
        print(j,trial.get('reason','generated'),flush=True)
        (out/'trials.json').write_text(json.dumps(trials,indent=2,allow_nan=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),*sys.argv[4:])
