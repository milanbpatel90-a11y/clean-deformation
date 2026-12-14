"""Run with python -m backend.geometry_fitting.worker on the API's private volume."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

import cv2
from PIL import Image

from backend.api.reconstruction_routes import private_root, queue
from backend.geometry_fitting.observations import full_silhouette
from backend.geometry_fitting.optimizer import Observation, fit_review
from backend.measurement.calibration import Calibration
from backend.models import Measurements
from backend.pipeline.deformation_pipeline import DeformationPipeline


def staging_root(token):
    if UUID(hex=token).hex!=token:
        raise ValueError("Invalid lease")
    return Path(__file__).resolve().parents[2]/"output/internal-review"/("worker-"+token)


def execute(job, token):
    jobs = queue()
    row = jobs.get(job, "", admin=True)
    refs = json.loads(row["payload"])
    def advance(state, result=None):
        jobs.advance(job, token, state, result)
    pipeline = DeformationPipeline()
    if row["state"] == "uploaded":
        advance("validating_references")
        for ref in refs:
            with Image.open(ref["path"]) as photo:
                if photo.width * photo.height > 24_000_000:
                    raise ValueError("oversized_image")
                photo.verify()
        advance("segmenting")
        front = next(ref["path"] for ref in refs if ref["view"] == "front")
        advance("measuring")
        estimate = pipeline.inspect_front_measurements(front, Calibration())
        advance("awaiting_confirmation", {"measurements":estimate, "views":[r["view"] for r in refs]})
        return
    values = json.loads(row["confirmed"])
    family = values.pop("family")
    color = values.pop("frame_color")
    material = values["material"]
    if (material, family) not in {("metal","geometric"), ("plastic","browline")}:
        raise ValueError("unsupported_template")
    if family == "browline":
        from backend.template_library.loader import TemplateLibrary
        defaults=TemplateLibrary().load("browline_orange").dimensions.model_dump()
        values=defaults | values
    target = Measurements(**values, shape=family, color=color)
    advance("deforming")
    work = staging_root(token)
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work) as directory:
        sample = Path(directory)/"review.glb"
        observations = []
        optical = {}
        for ref in refs:
            image = pipeline._imread(Path(ref["path"]))
            parts = pipeline.segmenter.segment(image).get("components", {})
            lenses = {k:v for k,v in parts.items() if k in ("left_lens","right_lens")}
            silhouette = full_silhouette(image, lenses)
            if silhouette is None:
                continue
            if ref["view"] == "front":
                optical = lenses
            scale = 256 / max(silhouette.shape)
            mask = cv2.resize(silhouette, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            observations.append(Observation(ref["view"],mask,held_out="quarter" in ref["view"],
                                            optical_areas_filled=bool(lenses)))
        if len(optical) != 2:
            raise ValueError("missing_bilateral_apertures")
        result = fit_review(target,optical,observations,sample,color,"browline_orange" if family=="browline" else "wire_reference_v1")
        advance("validating")
        out = private_root()/"artifacts"
        out.mkdir(parents=True, exist_ok=True)
        artifact = out/(token+".glb")
        try:
            shutil.copyfile(sample, artifact)
            advance("awaiting_review", result | {"private_artifact":artifact.name,"commercially_approved":False})
        except BaseException:
            artifact.unlink(missing_ok=True)
            raise


def run_one(timeout=600):
    jobs = queue()
    row = jobs.claim(timeout+60)
    if row is None:
        return False
    job, token = row["id"], row["lease"]
    try:
        subprocess.run([sys.executable,"-m",__spec__.name,"--execute",job,token],timeout=timeout,check=True)
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
        try:
            jobs.advance(job,token,"failed",error="processing_timeout" if isinstance(exc,subprocess.TimeoutExpired) else "processing_failed")
        except ValueError:
            pass  # The requester cancelled, or another worker recovered the lease.
    finally:
        staging=staging_root(token)
        if staging.is_dir() and not staging.is_symlink():
            shutil.rmtree(staging)
    return True


if __name__ == "__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("--once",action="store_true")
    parser.add_argument("--execute",nargs=2)
    args=parser.parse_args()
    if args.execute:
        try:
            execute(*args.execute)
        except ValueError as exc:
            code=str(exc)
            known={"oversized_image","unsupported_template","missing_bilateral_apertures"}
            queue().advance(*args.execute,"failed",error=code if code in known else "validation_failed")
    elif args.once:
        run_one()
    else:
        while True:
            if not run_one():
                time.sleep(2)
