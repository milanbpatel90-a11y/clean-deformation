"""Opt-in studio sunglasses preview. First photograph must be frontal."""

import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

from backend.geometry_fitting.observations import appearance, studio_foreground
from backend.geometry_fitting.sun import PROFILES, generate, load, optical_loop, target
from backend.pipeline.beta import ROOT, BetaPipeline, confidence


def select(masks, m, folder):
    scores = []
    for name, (_, _, _, (w, h, _, _)) in PROFILES.items():
        if abs((m.lens_width / m.lens_height) / (w / h) - 1) > 0.18:
            continue
        ref = load(name, folder)
        errors = [
            np.sqrt(
                np.mean(
                    np.sum(
                        (optical_loop(masks[k], 1) - optical_loop(ref[k], 1)) ** 2,
                        axis=1,
                    )
                )
            )
            for k in ref
        ]
        if max(errors) <= 0.05:
            scores.append((float(max(errors)), name))
    if not scores:
        raise ValueError("No compatible sunglass profile")
    return min(scores)


def clean_lens(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        raise ValueError("Empty lens")
    sizes = stats[1:, cv2.CC_STAT_AREA]
    if sizes.max() < 0.999 * sizes.sum():
        raise ValueError("Ambiguous disconnected lens")
    return np.uint8(labels == 1 + sizes.argmax()) * 255


def preview(views, folder, out):
    front = views[0]
    image = front["image"]
    masks = front["masks"].copy()
    fg = studio_foreground(image)
    if fg is None:
        raise ValueError("Need a light studio background")
    x, _y, w, h = cv2.boundingRect(fg)
    scale = 136 / w
    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    if confidence(front, "bridge") < 0.6:
        raise ValueError("Unverified bridge")
    boxes = []
    walls = []
    hinges = []
    for s in ("right", "left"):
        if confidence(front, s + "_lens") < 0.8 or confidence(front, s + "_rim") < 0.6:
            raise ValueError("Unverified lens or rim")
        if max(confidence(v, s + "_nose_pad") for v in views) >= 0.6:
            raise ValueError("Separate pad evidence")
        if not any(
            confidence(v, s + "_temple") >= 0.6 and confidence(v, s + "_rim") >= 0.6
            for v in views[1:]
        ):
            raise ValueError("Missing temple support")
        lens = masks[s + "_lens"] = clean_lens(masks[s + "_lens"])
        boxes.append(cv2.boundingRect(lens))
        c = max(
            cv2.findContours(lens, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
            key=cv2.contourArea,
        )
        xx, yy = c[:, 0].T
        wall = dist[yy, xx] * scale
        if np.mean(wall >= 1) < 0.8:
            raise ValueError("Full rim not established")
        walls.append(float(np.mean(np.minimum(wall, 5))))
        # Estimate the endpiece height from the outermost 2% of the visible frame.
        strip = (
            fg[:, x : x + w // 50] if s == "right" else fg[:, x + w - w // 50 : x + w]
        )
        rows = np.flatnonzero(strip.any(axis=1))
        if len(rows) < h * 0.04:
            raise ValueError("Missing endpiece")
        _bx, by, _bw, bh = boxes[-1]
        hinges.append((by + bh / 2 - np.median(rows)) / bh)
    (a, b, u, v), (e, f, p, q) = boxes
    if (
        max(abs(p - u) / u, abs(q - v) / v, abs(b - f) / v) > 0.08
        or abs(hinges[0] - hinges[1]) > 0.12
    ):
        raise ValueError("Non-frontal or inconsistent pair")
    cx, _, cw, _ = cv2.boundingRect(masks["bridge"])
    if not a + u <= cx + cw / 2 <= e:
        raise ValueError("Bridge outside gap")
    colors = appearance(image, {k: masks[k] for k in ("left_rim", "left_lens")})
    m = target(
        ((u + p) * scale / 2, (v + q) * scale / 2, (e - a - u) * scale, np.mean(walls)),
        colors["left_rim"],
        colors["left_lens"],
    )
    score, name = select(masks, m, folder)
    return generate(name, masks, m, float(np.mean(hinges)), out), score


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
