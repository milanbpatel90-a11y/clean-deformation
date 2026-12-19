"""Offline optical descriptors for review. Never download assets during an upload."""

import json
from pathlib import Path

import numpy as np

from backend.geometry_fitting.wire_frame import optical_loop

FILE = Path(__file__).with_name("review_profiles.json")


def loops(masks):
    return {key: optical_loop(mask, 1.0) for key, mask in masks.items()}


def profile(name, digest):
    data = json.loads(FILE.read_text())[name]
    result = {k: np.asarray(data[k], dtype=float) for k in ("left_lens", "right_lens")}
    if digest != data["source"] or any(
        a.shape != (64, 2) or not np.isfinite(a).all() for a in result.values()
    ):
        raise ValueError("Invalid review profile")
    return result


def compile_profiles(imported, sun):
    from backend.geometry_fitting.imported import SOURCES, read_masks
    from backend.geometry_fitting.sun import PROFILES, load

    def encode(masks, digest):
        return dict(
            source=digest, **{k: a.round(8).tolist() for k, a in loops(masks).items()}
        )

    data = {k: encode(load(k, sun), spec[1]) for k, spec in PROFILES.items()}
    data["glasses1"] = encode(
        read_masks("glasses1", imported / "glasses1.glb"), SOURCES["glasses1"]["sha256"]
    )
    FILE.write_text(json.dumps(data, sort_keys=True) + "\n")
