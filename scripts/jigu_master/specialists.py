"""Compare existing review specialists with original held-out semantic masks."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from collections import defaultdict
from tempfile import TemporaryDirectory
import shutil

import cv2
import numpy as np

from backend.segmentation.hinge_review import HingeReview
from backend.geometry_fitting.observations import temple_trace


def run(master, package):
    digest = hashlib.sha256((package / "pads.torchscript").read_bytes()).hexdigest()
    if digest != "69817bc1d21aae00259456b399f8607a0ab088b4b005811db076ddf62112335e":
        raise ValueError("Unexpected V5 pad specialist")
    hinge = HingeReview(package / "Jigu-CPU.torchscript")
    scores = defaultdict(list)
    trace_attempts = traced = 0
    with TemporaryDirectory() as directory:
        # Historical predictor loads its assets relative to the module.
        folder = Path(directory)
        for file in ("predict.py", "data.py"):
            shutil.copy(Path("experiments/jigu/anatomy/v5") / file, folder)
        for file in ("index.csv", "Jigu-CPU.torchscript", "pads.torchscript", "metrics.json"):
            shutil.copy(package / file, folder)
        sys.path.insert(0, directory)
        from predict import Segmenter
        pad = Segmenter()
        with (master / "manifests/dataset_manifest.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for r in rows:
            if r["split"] != "test":
                continue
            rid = r["id"]
            image = cv2.imread(str(master / "images/test" / (rid + ".jpg")))
            gt = cv2.imread(str(master / "original_masks" / (rid + ".png")), -1)
            parts = hinge.segment(image)["components"]
            pred = {8: parts["left_hinge"], 9: parts["right_hinge"]}
            if r["view_name"] == "front":
                pads = pad.segment(image, confirmed_front=True)
                pred.update({10: pads["left_pad"], 11: pads["right_pad"]})
            if r["view_name"] == "side":
                for side in ("left", "right"):
                    arm = parts[side + "_temple"]
                    if not arm.any():
                        continue
                    trace_attempts += 1
                    try:
                        temple_trace(arm, None, profile_confirmed=True, frame_mask=parts[side + "_rim"])
                        traced += 1
                    except ValueError:
                        pass
            for k, mask in pred.items():
                p = (mask > 0) & (gt != 255)
                g = gt == k
                union = np.count_nonzero(p | g)
                if union:
                    scores[k].append(np.count_nonzero(p & g) / union)
    print(json.dumps({k: [len(v), np.mean(v)] for k, v in scores.items()}))
    print("Geometric trace", traced, trace_attempts)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
