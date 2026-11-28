"""Seeded boundary, pairwise and interior Browline trials with reload and format checks."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import time

import numpy as np

OUT=Path("reports/production_hardening_phase3")
ROOT=Path("templates/production/browline_orange")


def trial(job):
    from backend.models import Measurements
    from backend.pipeline.review_generation import generate_review
    idx,kind,values=job
    temp=Path("output/internal-review")/f"sweep-{os.getpid()}.glb"
    start=time.perf_counter()
    result=dict(index=idx,stratum=kind,parameters=json.dumps(values),valid=False,geometry="",khronos_errors="",sha256="",seconds=0)
    try:
        measured=generate_review(Measurements(**values),temp)
        errors=int(subprocess.check_output(["node","-e",
            "require('./output/gltf-validation/node_modules/gltf-validator').validateBytes(new Uint8Array(require('fs').readFileSync(process.argv[1]))).then(r=>console.log(r.issues.numErrors))",str(temp)],text=True))
        result.update(valid=errors==0,geometry=json.dumps(measured),khronos_errors=errors,
                      sha256=hashlib.sha256(temp.read_bytes()).hexdigest())
        if idx in (0,2,10) and errors==0:
            p=OUT/"samples"/f"browline_{idx}.glb"
            p.parent.mkdir(exist_ok=True,parents=True)
            p.write_bytes(temp.read_bytes())
    except ValueError as exc:
        result["geometry"]=str(exc)
    finally:
        temp.unlink(missing_ok=True)
    result["seconds"]=round(time.perf_counter()-start,3)
    return result


def jobs(count):
    meta=json.loads((ROOT/"metadata.json").read_text())
    base=meta["dimensions"]|dict(shape=meta["shape"],material=meta["material"])
    ranges=json.loads((ROOT/"descriptor.json").read_text())["safe_ranges"]|{"ear_bend_delta":[-3,3],"rim_thickness":[2.55,2.85]}
    rng=np.random.default_rng(2703)
    cases=[("native",{})]
    for k,r in ranges.items():
        cases.extend(("endpoint",{k:x}) for x in r)
    for a,b in itertools.combinations(ranges,2):
        cases.extend(("pairwise",{a:x,b:y}) for x,y in itertools.product(ranges[a],ranges[b]))
    cases.extend(("invalid",{k:r[1]+1}) for k,r in ranges.items())
    while len(cases)<count:
        cases.append(("random",{k:round(rng.uniform(*r),4) for k,r in ranges.items()}))
    return [(i,k,base|v) for i,(k,v) in enumerate(cases[:count])]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--count",type=int,default=1050)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool, (OUT/"parameter_sweep_results.csv").open("w",newline="") as handle:
        writer=None
        for result in pool.map(trial,jobs(args.count)):
            if writer is None:
                writer=csv.DictWriter(handle,fieldnames=list(result))
                writer.writeheader()
            writer.writerow(result)
            handle.flush()
