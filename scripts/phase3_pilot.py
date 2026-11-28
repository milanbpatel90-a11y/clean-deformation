"""Repeat the supplied reference groups and distinguish measurement and template holds."""
import csv
import json
import time
from pathlib import Path

from backend.fusion.measurement_fuser import MeasurementFuser
from backend.fusion.view_classifier import ViewClassifier
from backend.measurement.calibration import Calibration, FIELDS, apply_calibration, front_pixel_spans, require_confirmation
from backend.pipeline.deformation_pipeline import DeformationPipeline
from backend.pipeline.review_generation import generate_review

OUT=Path("reports/production_hardening_phase3")


def main():
    pipeline=DeformationPipeline()
    items=json.loads(Path("reports/production_hardening_phase2/pilot_manifest.json").read_text())
    rows=[]
    for i,item in enumerate(items):
        start=time.perf_counter()
        views=[]
        root=Path.home()/"Desktop"
        truth=item.get("reference_dimensions_mm",{})
        row=dict(product=i+1,inputs=json.dumps(item["views"]),merchant_ground_truth=json.dumps(truth),segmentation=None,
                 image_estimates=None,errors_mm=None,calibration_source=None,corrected=None,selected_template=None,
                 compatibility=None,actual_geometry=None,glb_validation=None,visual_similarity=None,commercial_approved=False)
        evidence=[]
        front=None
        for path in item["views"]:
            image=pipeline._imread(root/path)
            if image is None:
                continue
            masks=pipeline.segmenter.segment(image)
            mask=masks["front"]
            view=ViewClassifier().classify_view(image,mask) if mask.any() else "unknown"
            evidence.append(dict(path=path,view=view,components=sorted(masks.get("components",{})),
                                 geometry_assisted=masks.get("geometry_assisted",False),detected=bool(mask.any())))
            if not mask.any():
                continue
            style=pipeline.classifier.classify_style(image,mask)
            m,_=pipeline.measurer.extract_from_images(image,mask=mask,shape=style.shape,material=style.material,
                        nose_pads=style.nose_pads,components=masks.get("components"),component_detections=masks.get("component_detections"))
            views.append((view,m))
            if view=="front" and front is None:
                front=(m,front_pixel_spans(mask,masks.get("components")))
        row["segmentation"]=json.dumps(evidence)
        try:
            if front is None:
                raise ValueError("No usable near-frontal observation")
            fused=MeasurementFuser().fuse(views)
            estimate=apply_calibration(fused,Calibration(frame_width=truth.get("frame_width")),front[1])
            row["image_estimates"]=json.dumps({k:dict(value=getattr(estimate,k),**estimate.measurement_evidence[k]) for k in FIELDS})
            row["errors_mm"]=json.dumps({k:round(getattr(estimate,k)-truth[k],3) for k in truth if k!="frame_width"})
            row["calibration_source"]="merchant dimension card" if truth else "no absolute scale"
            # Directly supplied card dimensions are retained even when the unverified image scale disagrees.
            final=apply_calibration(fused,Calibration(**truth))
            row["corrected"]=json.dumps({k:getattr(final,k) for k in FIELDS})
            require_confirmation(final)
            result=generate_review(final,OUT/"samples"/f"pilot_{i+1}.glb")
            row.update(selected_template="browline_orange",compatibility="passed",actual_geometry=json.dumps(result))
        except ValueError as exc:
            row["compatibility"]=str(exc)
        paths=[root/path for path in item["views"]]
        destination=Path("output")/f"phase3-pilot-{i+1}.glb"
        try:
            if len(paths)>1:
                pipeline.run_from_multiple_images(paths,output_path=destination,calibration=Calibration(**truth))
            else:
                pipeline.run_from_images(paths[0],output_path=destination,calibration=Calibration(**truth))
            row["merchant_generation_result"]="exported"
        except ValueError as exc:
            row["merchant_generation_result"]=str(exc)
        row["seconds"]=round(time.perf_counter()-start,3)
        rows.append(row)
    with (OUT/"real_product_validation.csv").open("w",newline="",encoding="utf8") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
