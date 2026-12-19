"""Run JIGU internal preview on a single product in arbitrary view order."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import torch

from backend.pipeline.beta import ROOT
from backend.pipeline.unified import UnifiedPipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("photos", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(3)
    out = ROOT / "output/internal-review/unified" / (uuid4().hex + ".glb")
    report = UnifiedPipeline().run(args.photos, out)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["workflow"], report["template"], out)
