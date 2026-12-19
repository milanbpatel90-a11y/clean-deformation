"""Opt-in trial of source profile matching for four or five photos of a single product."""

import argparse
import hashlib
from pathlib import Path

import cv2
import torch

from backend.geometry_fitting.imported import export_product
from backend.pipeline.beta import ROOT, BetaPipeline


def run(folder, photos):
    if len(photos) not in (4, 5) or len(
        {hashlib.sha256(p.read_bytes()).digest() for p in photos}
    ) != len(photos):
        raise ValueError("Expected four or five distinct photos")
    model = BetaPipeline().model
    views = []
    for path in photos:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError("Unreadable product photo")
        views.append(dict(image=image, **model.segment_detailed(image)))
    out = ROOT / "output/internal-review/imported-products"
    out.mkdir(exist_ok=True, parents=True)
    path = out / (hashlib.sha256(photos[0].read_bytes()).hexdigest() + ".glb")
    print(export_product(views, folder, path), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("photos", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(args.folder, args.photos)
