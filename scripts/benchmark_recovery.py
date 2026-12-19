"""Reproduce the studio benchmark from the original photos, without annotations."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import torch

from backend.pipeline.beta import ROOT
from backend.pipeline.unified import UnifiedPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path, help="Directory containing real_*.jpg")
    args = parser.parse_args()
    reports = ROOT / "reports"
    with (reports / "jigu_task02/dataset_manifest.csv").open() as file:
        hashes = {
            r["id"]: r["source_sha256"]
            for r in csv.DictReader(file)
            if r["split"] == "test"
        }
    rows = json.loads((reports / "beta/trials.json").read_text())
    baseline = {
        row["product"]: row
        for row in json.loads((reports / "unified/trials.json").read_text())
    }
    ids = [i for row in rows for i in row["ids"]]
    if (
        len(ids) != len(hashes)
        or set(ids) != set(hashes)
        or len(rows) != len(baseline)
        or {r["product"] for r in rows} != set(baseline)
    ):
        raise RuntimeError("Benchmark cohort changed")
    folder = ROOT / "output/internal-review" / uuid4().hex
    folder.mkdir(parents=True)
    torch.set_num_threads(4)
    pipeline = UnifiedPipeline()
    results = []
    for index, row in enumerate(rows):
        product = row["product"]
        paths = []
        for key in reversed(row["ids"]):
            photo = args.images / (key + ".jpg")
            if hashlib.sha256(photo.read_bytes()).hexdigest() != hashes[key]:
                raise RuntimeError(f"Photo mismatch for {key}")
            paths.append(photo)
        entry = {"product": product, "prior": "sha256" in baseline[product]}
        try:
            result = pipeline.run(paths, folder / f"{index}.glb")
            result.pop("measured")
            entry.update(result)
        except ValueError as error:
            entry["error"] = str(error)
        results.append(entry)
    (folder / "trials.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    count = sum("sha256" in row for row in results)
    print(f"{count}/{len(rows)} previews in {folder}")
    if count < 0.8 * len(rows) or any(r["prior"] and "error" in r for r in results):
        raise SystemExit("Coverage target or baseline preservation failed")


if __name__ == "__main__":
    main()
