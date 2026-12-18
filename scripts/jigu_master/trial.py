"""Product-disjoint multi-view trial and bounded, uncalibrated wire previews."""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from backend.geometry_fitting.observations import appearance
from backend.geometry_fitting.wire_frame import build
from backend.models import Measurements
from backend.pipeline.deformation_pipeline import DeformationPipeline
from backend.pipeline.review_generation import export_review
from backend.segmentation.segmenter import GlassesSegmenter, JIGU_FILE


def products(root):
    groups = defaultdict(list)
    with (root / "manifests/dataset_manifest.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    seen = {r["product"] for r in rows if r["split"] != "test"}
    hashes = {r["source_sha256"] for r in rows if r["split"] != "test"}
    for r in rows:
        if r["split"] == "test":
            groups[r["category"], r["product"]].append(r)
    for category in ("eyeglasses", "sunglasses"):
        keys = sorted(k for k in groups if k[0] == category)
        if len(keys) < 5:
            raise ValueError("Need five test products per category")
        for _, name in keys[:5]:
            photos = sorted(groups[category, name], key=lambda r: int(r["view"]))
            paths = [root / "images/test" / (r["id"] + ".jpg") for r in photos]
            ids = {hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
            if name in seen or len(paths) != 4 or len(ids) != 4 or ids & hashes:
                raise ValueError(name)
            yield name, paths, ["perspective" if r["view_name"] == "angled" else r["view_name"] for r in photos]


def preview(m, image, parts, path):
    # This existing review family has a narrow supported range. Retain the
    # unrestricted pipeline estimates in the trial record for comparison.
    limits = dict(frame_width=(132,138), lens_width=(48,52), lens_height=(43,47),
                  temple_length=(135,145), bridge_width=(16,20), rim_thickness=(.95,1.6))
    params = {k: float(np.clip(m[k], *bounds)) for k, bounds in limits.items()}
    lenses = {}
    for key in ("left_lens", "right_lens"):
        if key not in parts:
            raise ValueError("missing " + key)
        contours = cv2.findContours(parts[key], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        lenses[key] = cv2.drawContours(np.zeros_like(parts[key]), [max(contours, key=cv2.contourArea)], -1, 255, -1)
    colors = appearance(image, parts)
    color = colors.get("left_rim", colors.get("rim", "#555555"))
    tint = colors.get("left_lens", "#dddddd")
    target = Measurements(**params, shape="geometric", material="metal", nose_pads=False,
                          color=color, lens_color=tint, lens_opacity=.8 if sum(bytes.fromhex(tint[1:])) < 420 else .2)
    scene = build(target, lenses, .75, color=color)
    export_review(scene, path, target, "wire_reference_v1")
    return dict(params=params, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main(root):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    out = Path("output/internal-review/jigu11")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for model in (JIGU_FILE, "best.pt"):
        pipe = DeformationPipeline()
        if model != JIGU_FILE:
            pipe.segmenter = GlassesSegmenter(Path("models") / model)
        if pipe.segmenter.model_type != "yolo:" + model:
            raise RuntimeError("Unexpected checkpoint. Check DEFIRM_YOLO_MODEL.")
        print(model, pipe.segmenter._model.names)
        for name, paths, roles in products(root):
            row = dict(product=name, model=model, photos=[p.stem for p in paths])
            def record(m, views):
                row.update(views=views, estimates=m)
            path = out / (name.replace("/", "_") + "_" + model.removesuffix(".pt") + ".glb")
            try:
                pipe.run_from_multiple_images(paths, output_path=path, review_observer=record, view_roles=roles)
            except ValueError as exc:
                row["release_error"] = str(exc)
                if str(exc).startswith("Merchant measurement confirmation required"):
                    image = pipe._imread(paths[roles.index("front")])
                    parts = pipe.segmenter.segment(image)["components"]
                    try:
                        row["preview"] = preview(row["estimates"], image, parts, path)
                    except ValueError as err:
                        row["preview_error"] = str(err)
            print(name, row.get("preview_error", row.get("preview", row.get("release_error"))))
            records.append(row)
            (out / "trial.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
