"""Package Jigu-11-Component-Master into the deliverable zip + SHA-256.

Writes ``<out>/Jigu-11-Component-Master.zip`` containing the dataset tree
(images, labels, original_masks, manifests, reports, quarantine, data.yaml)
and a ``SHA256SUMS``-style sidecar ``Jigu-11-Component-Master.zip.sha256``.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    zip_path = args.out / "Jigu-11-Component-Master.zip"
    root_name = "Jigu-11-Component-Master"

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED,
                         compresslevel=6) as z:
        for path in sorted(args.master.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(args.master)
            # skip the zip itself if it lives inside master
            if rel.parts[0] == root_name:
                continue
            z.write(path, f"{root_name}/{rel.as_posix()}")

    digest = sha256_file(zip_path)
    (args.out / "Jigu-11-Component-Master.zip.sha256").write_text(
        f"{digest}  Jigu-11-Component-Master.zip\n", encoding="utf-8")
    size_mb = zip_path.stat().st_size / 1e6
    print(f"{zip_path}  {size_mb:.1f} MB")
    print(f"sha256: {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
