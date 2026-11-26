"""Validate component polygon labels before fine-tuning the six-class checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np

NAMES = ["eyewear_rim", "eyewear_temple", "bridge", "left_lens", "right_lens", "nose_pad"]


def validate(root):
    for split in ("train", "val"):
        found = set()
        for image in (root/"images"/split).glob("*"):
            if image.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            label = root/"labels"/split/(image.stem+".txt")
            for line in label.read_text().splitlines():
                tokens = line.split()
                category = int(tokens[0])
                points = np.asarray(tokens[1:], dtype=float).reshape(-1,2)
                if (category not in range(len(NAMES)) or len(points)<3 or
                        not np.isfinite(points).all() or points.min()<0 or points.max()>1):
                    raise ValueError(f"Invalid component polygon in {label}")
                found.add(category)
        if found != set(range(len(NAMES))):
            raise ValueError(f"{split} missing component classes: {sorted(set(range(len(NAMES)))-found)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--train",action="store_true")
    args = parser.parse_args()
    validate(args.dataset)
    if args.train:
        from ultralytics import YOLO
        target = Path("output/component-training.yaml")
        target.parent.mkdir(exist_ok=True)
        target.write_text(json.dumps(dict(path=str(args.dataset.resolve()), train="images/train",
                                          val="images/val", names=NAMES),indent=2))
        YOLO("models/best.pt").train(data=str(target), device="cpu", imgsz=640, epochs=50, seed=0,
                                     deterministic=True, project="output/training", name="eyewear-components")
