"""Opt-in studio sunglasses preview. First photograph must be frontal."""

import hashlib
import sys
from pathlib import Path

import cv2
from backend.pipeline.beta import ROOT, BetaPipeline
from backend.pipeline.sunglasses import preview, clean_lens as clean_lens


def main(folder, paths):
    if len(paths) not in (4, 5) or len(
        {hashlib.sha256(p.read_bytes()).digest() for p in paths}
    ) != len(paths):
        raise ValueError("Need four or five different photos")
    model = BetaPipeline().model
    views = []
    for p in paths:
        image = cv2.imread(str(p))
        if image is None:
            raise ValueError("Unreadable input")
        views.append(dict(image=image, **model.segment_detailed(image)))
    dest = (
        ROOT
        / "output/internal-review/sun-products"
        / (hashlib.sha256(paths[0].read_bytes()).hexdigest() + ".glb")
    )
    result, score = preview(views, folder, dest)
    print(result["profile"], score, dest)


if __name__ == "__main__":
    main(Path(sys.argv[1]), list(map(Path, sys.argv[2:])))
