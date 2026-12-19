"""Download pinned GLB sources on demand. Keep third party files outside the registries."""

import hashlib
import json
import sys
from pathlib import Path
from urllib.request import urlopen

from backend.geometry_fitting.imported import ACTIVE, SOURCES, build
from backend.pipeline.beta import ROOT


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    out = ROOT / "output/internal-review/imported"
    out.mkdir(exist_ok=True, parents=True)
    failed = []
    for name in ACTIVE:
        path = folder / (name + ".glb")
        if not path.exists():
            with urlopen(SOURCES[name]["url"], timeout=60) as response:
                data = response.read(5_000_001)
            if hashlib.sha256(data).hexdigest() != SOURCES[name]["sha256"]:
                raise ValueError("Download changed: " + name)
            path.write_bytes(data)
        for delta in (0, -1, 1):
            glb = out / f"{name}_{delta}.glb"
            try:
                report = build(name, path, glb, delta)
                glb.with_suffix(".json").write_text(
                    json.dumps(report, indent=2, allow_nan=False)
                )
                print(glb.name, "PASS", flush=True)
            except ValueError as exc:
                failed.append(glb.name)
                print(glb.name, str(exc), flush=True)
    if failed:
        raise SystemExit("Rejected " + str(failed))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
