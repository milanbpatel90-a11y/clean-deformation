"""Run the normal generation entry points on a local, path-only product manifest."""
import argparse
import csv
import json
import time
from pathlib import Path
from unittest.mock import patch

from backend.pipeline.deformation_pipeline import DeformationPipeline


def main(root):
    output = Path("reports/production_hardening_phase2")
    pipeline = DeformationPipeline()
    rows = []
    for item in json.loads((output/"pilot_manifest.json").read_text()):
        start = time.perf_counter()
        paths = [root / view for view in item["views"]]
        row = dict(reference=item["reference"], inputs=json.dumps(item["views"]), segmentation=None,
                   measurement_confidence=None, selected_template=None, matching_confidence=None,
                   merchant_dimensions=json.dumps(item.get("reference_dimensions_mm")), requested_dimensions=None, final_dimensions=None,
                   lens_seating=None, hinge_attachment=None, temple_length_error=None, self_intersections=None,
                   glb_validation=None, rendered_preview=None, approval="withheld", failure=None)
        try:
            image = pipeline._imread(paths[0])
            details = pipeline.segmenter.segment_detailed(image)
            row["segmentation"] = json.dumps(sorted(details["masks"]))
            width = item.get("reference_dimensions_mm", {}).get("frame_width")
            destination = Path("output") / f"phase2-pilot-{len(rows)+1}.glb"
            extract = pipeline.feature_extractor.from_measurements
            def record(measurements, *args, **kwargs):
                fields = ("frame_width","lens_width","lens_height","bridge_width","temple_length")
                row["requested_dimensions"] = json.dumps({k:getattr(measurements,k) for k in fields})
                return extract(measurements,*args,**kwargs)
            view_measure = pipeline.measurer.extract_from_images
            evidence = []
            def measure(*args,**kwargs):
                m,contour = view_measure(*args,**kwargs)
                evidence.append(m.measurement_evidence)
                row["measurement_confidence"] = json.dumps(evidence)
                return m,contour
            with patch.object(pipeline.feature_extractor,"from_measurements",side_effect=record), patch.object(
                    pipeline.measurer,"extract_from_images",side_effect=measure):
                if len(paths) > 1:
                    result = pipeline.run_from_multiple_images(paths, output_path=destination, known_frame_width_mm=width)
                else:
                    result = pipeline.run_from_images(paths[0], output_path=destination, known_frame_width_mm=width)
            row["selected_template"] = result.get("template_name")
            row["glb_validation"] = result.get("validation")
        except Exception as exc:
            row["failure"] = f"{type(exc).__name__}: {exc}"
        row["runtime_seconds"] = round(time.perf_counter()-start, 3)
        rows.append(row)
    with (output/"real_product_validation.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference_root", type=Path)
    main(parser.parse_args().reference_root)
