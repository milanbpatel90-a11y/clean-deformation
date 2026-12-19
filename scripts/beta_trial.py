"""Run against the extracted Jigu V2 archive. Images stay local."""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from backend.pipeline.beta import ROOT, BetaPipeline


def verified(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Source mismatch for {path.name}")
    return path


def training_ranges(root, rows):
    """Projected dimensions on a nominal 136 mm front. No test masks."""
    samples = []
    for row in rows:
        if row["split"] != "train" or row["view"] != "0":
            continue
        path = verified(root / "masks" / (row["id"] + ".png"), row["mask_sha256"])
        m = cv2.imread(str(path), 0)
        pair = sorted(cv2.boundingRect(np.uint8(m == i)) for i in (1, 2))
        width = cv2.boundingRect(np.uint8((m > 0) & (m < 12)))[2]
        if all(box[2] for box in pair):
            samples.append(
                [
                    (pair[0][2] + pair[1][2]) * 68 / width,
                    (pair[0][3] + pair[1][3]) * 68 / width,
                    (pair[1][0] - pair[0][0] - pair[0][2]) * 136 / width,
                ]
            )
    return {
        "n": len(samples),
        "columns": ["lens_width", "lens_height", "bridge_width"],
        "percentiles": [2, 50, 98],
        "nominal_mm": np.percentile(samples, [2, 50, 98], axis=0).tolist(),
    }


def main(root, unified=False):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    out = ROOT / "output/internal-review" / ("unified" if unified else "beta")
    out.mkdir(exist_ok=True, parents=True)
    with (ROOT / "reports/jigu_task02/dataset_manifest.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    print(training_ranges(root, rows))
    other = {r["product"] for r in rows if r["split"] != "test"}
    groups = defaultdict(list)
    for r in rows:
        if r["split"] == "test":
            groups[r["product"]].append(r)
    if other.intersection(groups) or len(groups) < 30:
        raise ValueError("Insufficient disjoint products")
    if unified:
        from backend.pipeline.unified import UnifiedPipeline

        pipeline = UnifiedPipeline()
    else:
        pipeline = BetaPipeline()
    records = []
    for j, (name, photos) in enumerate(groups.items()):
        if unified:
            photos = list(reversed(photos))
        paths = [
            verified(root / "images" / (r["id"] + ".jpg"), r["source_sha256"])
            for r in photos
        ]
        row = {"product": name, "ids": [p.stem for p in paths]}
        dest = out / f"{j}.glb"
        if dest.exists():
            raise FileExistsError("Move previous beta results before rerunning")
        try:
            row["result"] = pipeline.run(paths, dest)
        except ValueError as exc:
            row["error"] = str(exc)
        print(j, row.get("error", "PASS"), flush=True)
        records.append(row)
        (out / "trials.json").write_text(json.dumps(records, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--unified" in sys.argv[2:])
