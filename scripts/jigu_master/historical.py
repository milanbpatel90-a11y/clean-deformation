"""Score the historical 192x96 Jigu PyTorch model on the shared semantic split."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from experiments.jigu.anatomy.model.network import Jigu, names


@torch.inference_mode()
def score(root, weights):
    if hashlib.sha256(weights.read_bytes()).hexdigest() != "f4d6819f28fd990baab87b3279615fff040475cfe1c00f7e06cb4c49dafe159b":
        raise ValueError("Unexpected historical checkpoint")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net = Jigu().eval()
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(checkpoint["state"])
    stats = {name: [] for name in names[1:10]}
    with (root / "manifests/dataset_manifest.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "test"]
    for r in rows:
        image = cv2.imread(str(root / "images/test" / (r["id"] + ".jpg")))
        gt = cv2.imread(str(root / "original_masks" / (r["id"] + ".png")), -1)
        rgb = cv2.resize(image, (192,96), interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
        pred = net(torch.from_numpy(rgb).permute(2,0,1)[None]).argmax(1)[0].numpy().astype(np.uint8)
        pred = cv2.resize(pred, image.shape[1::-1], interpolation=cv2.INTER_NEAREST_EXACT)
        # Rows and columns give reference and predicted areas, ignoring 255.
        valid = gt != 255
        table = np.bincount((gt[valid]*10 + pred[valid]), minlength=120).reshape(12,10)
        for k in range(1,10):
            inter = table[k,k]
            union = table[k].sum() + table[:,k].sum() - inter
            if union:
                stats[names[k]].append(inter / union)
    print(len(rows), checkpoint["epoch"], json.dumps({k:float(np.mean(v)) for k,v in stats.items()}))


if __name__ == "__main__":
    score(*map(Path, sys.argv[1:]))
