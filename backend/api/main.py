"""FastAPI endpoints for template deformation VTO pipeline."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from backend.api.processing import run_generation
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

from backend.auth import (
    SESSION_COOKIE_NAME,
    admin_router,
    auth_router,
    csrf_token_is_valid,
    get_current_user,
    get_current_user_optional,
    local_viewer_enabled,
    require_roles,
)
from backend.models import FrameMaterial, FrameShape, Measurements
from backend.pipeline import DeformationPipeline
from backend.template_library.loader import TemplateLibrary
from backend.api import rim_detection_routes, video_extraction_routes


app = FastAPI(
    title="Jigu Deformation API",
    description="Eyewear template deformation and virtual try-on — protected with role-based accounts",
    version="1.2.0",
)

# The browser viewer is served by this same application. Cross-origin access is
# disabled unless explicitly allowlisted for a separate trusted frontend.
allowed_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]
if allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["Content-Type", "X-CSRF-Token"],
    )


@app.middleware("http")
async def csrf_protection(request: Request, call_next):
    """Require the double-submit CSRF token on authenticated state changes."""
    safe_methods = {"GET", "HEAD", "OPTIONS"}
    exempt_paths = {"/api/auth/login", "/api/auth/setup"}
    if (
        request.method not in safe_methods
        and request.url.path not in exempt_paths
        and request.cookies.get(SESSION_COOKIE_NAME)
        and not csrf_token_is_valid(request)
    ):
        return JSONResponse(
            status_code=403,
            content={"detail": "CSRF validation failed. Refresh the page and try again."},
        )
    return await call_next(request)


OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

PREFERRED_TEMPLATES = (
    "rectangle_metal",
    "cat_eye_gold",
    "round_wire_metal",
    "oversized_clear",
    "slim_rectangle_steel",
    "rectangle_plastic",
)

from backend.measurement.calibration import Calibration

pipeline = DeformationPipeline()
library = TemplateLibrary()
viewer_dir = Path(__file__).resolve().parents[2] / "viewer"

from backend.api import reconstruction_routes, asset_access

app.include_router(reconstruction_routes.router)
app.include_router(auth_router)
app.include_router(admin_router)
app.include_router(rim_detection_routes.router)
app.include_router(video_extraction_routes.router)


def _pick_active_template(available: list[str]) -> str | None:
    for name in PREFERRED_TEMPLATES:
        if name in available:
            return name
    return available[0] if available else None


@app.get("/", include_in_schema=False)
def root(request: Request):
    """Send signed-in users to the viewer and everyone else to the login page."""
    return RedirectResponse(
        url="/viewer/" if local_viewer_enabled(request) or get_current_user_optional(request) else "/login",
        status_code=303,
    )


@app.get("/login", include_in_schema=False)
def login_page(request: Request):
    if local_viewer_enabled(request) and request.query_params.get("owner") != "1":
        return RedirectResponse("/viewer/", status_code=303)
    return FileResponse(viewer_dir / "login.html")


@app.get("/viewer", include_in_schema=False)
@app.get("/viewer/", include_in_schema=False)
def viewer_page(request: Request):
    if not local_viewer_enabled(request):
        get_current_user(request)
    return FileResponse(viewer_dir / "index.html")


@app.get("/admin", include_in_schema=False)
@app.get("/admin/", include_in_schema=False)
def admin_page(user: dict = Depends(require_roles("owner"))):
    return FileResponse(viewer_dir / "admin.html")


@app.get("/review/reconstruct", include_in_schema=False)
def review_dashboard(user: dict = Depends(require_roles("owner","editor","operator"))):
    return FileResponse(viewer_dir / "reconstruction.html", headers={"Cache-Control":"no-store"})


@app.get("/owner/vto-acceptance", include_in_schema=False)
def vto_acceptance(user: dict = Depends(require_roles("owner"))):
    return FileResponse(viewer_dir / "vto_acceptance.html", headers={"Cache-Control":"no-store"})


@app.get("/api")
def api_info():
    return {
        "service": "defirmation",
        "version": "1.2.0",
        "authentication": "session-cookie",
        "endpoints": {
            "health": "GET /api/health",
            "auth_status": "GET /api/auth/status",
            "login": "POST /api/auth/login",
            "setup_owner": "POST /api/auth/setup (one-time)",
            "current_user": "GET /api/auth/me",
            "admin_users": "GET/POST /api/admin/users (Owner only)",
            "deform_from_images": "POST /api/deform",
            "deform_from_multi_view": "POST /api/deform/multi-view",
            "deform_from_measurements": "POST /api/deform/measurements",
            "templates": "GET /api/templates",
            "download": "GET /api/output/{filename}",
            "rim_detection": "/api/rim-detection/* (Owner/Editor)",
            "video_extraction": "/api/video-extraction/* (upload a glasses video to auto-extract reference images)",
            "viewer": "GET /viewer/",
        },
    }


def generation_status():
    """Report operational dependencies without exposing local paths."""
    from tempfile import TemporaryFile
    blockers = []
    try:
        available = library.production_names()
    except (ValueError, KeyError, TypeError, OSError, AttributeError, RuntimeError):
        available = []
        blockers.append("invalid_template_registry")
    if not available and not blockers:
        blockers.append("no_approved_template")
    try:
        with TemporaryFile(dir=OUTPUT_DIR) as probe:
            probe.write(b"1")
            probe.flush()
    except OSError:
        blockers.append("output_unavailable")
    return {
        "templates_available": len(available),
        "generation_ready": not blockers,
        "blockers": blockers,
        "active_template": _pick_active_template(available),
        "preferred_templates": [t for t in PREFERRED_TEMPLATES if t in available],
    }


@app.get("/api/health")
def health():
    """Keep liveness separate from generation readiness."""
    return {"status": "ok", "version": app.version, **generation_status()}


@app.get("/api/ready")
def ready():
    """Downstream job dispatchers should require HTTP 200 here."""
    status = generation_status()
    return JSONResponse(status, status_code=200 if status["generation_ready"] else 503)


async def _read_product_image(upload):
    limit = 16 * 1024 * 1024
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Each product image must be 16 MiB or smaller")
    return data


@app.get("/api/templates")
def list_templates(user: dict = Depends(get_current_user)):
    available = library.production_names()
    active = _pick_active_template(available)
    return {
        "templates": available,
        "preferred": [t for t in PREFERRED_TEMPLATES if t in available],
        "active": active,
    }


@app.post("/api/calibrate/front")
async def inspect_measurements(front: UploadFile = File(...), calibration_json: str = Form("{}"),
        user: dict = Depends(require_roles("owner", "editor", "operator"))):
    from tempfile import TemporaryDirectory
    try:
        calibration=Calibration.model_validate_json(calibration_json)
        with TemporaryDirectory(dir=OUTPUT_DIR) as directory:
            path=Path(directory)/"front"
            path.write_bytes(await _read_product_image(front))
            return await run_generation(pipeline.inspect_front_measurements,path,calibration)
    except ValueError as exc:
        raise HTTPException(status_code=400,detail=str(exc)) from exc


@app.post("/api/deform")
async def deform_from_images(
    front: UploadFile = File(..., description="Front product image"),
    side: UploadFile | None = File(None, description="Side product image"),
    top: UploadFile | None = File(None, description="Top product image"),
    color: str = Form("#d9a7a2"),
    template: str | None = Form(None),
    known_frame_width_mm: float | None = Form(None, gt=0),
    calibration_json: str | None = Form(None),
    user: dict = Depends(require_roles("owner", "editor", "operator")),
):
    """Upload up to 3 images (front, side, top), detect measurements, deform template, export GLB."""
    job_id = uuid.uuid4().hex[:12]
    work_dir = OUTPUT_DIR / f"_upload_{job_id}"
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        front_path = work_dir / "front.jpg"
        front_bytes = await _read_product_image(front)
        if not front_bytes:
            raise ValueError("Front image upload is empty — please re-select the file and try again.")
        front_path.write_bytes(front_bytes)

        side_path = None
        if side and side.filename:
            side_bytes = await _read_product_image(side)
            if side_bytes:
                side_path = work_dir / "side.jpg"
                side_path.write_bytes(side_bytes)

        top_path = None
        if top and top.filename:
            top_bytes = await _read_product_image(top)
            if top_bytes:
                top_path = work_dir / "top.jpg"
                top_path.write_bytes(top_bytes)

        out_path = OUTPUT_DIR / f"{job_id}.glb"
        result = await run_generation(pipeline.run_from_images,
            front_path,
            side_path,
            out_path,
            color=color,
            template_override=template,
            top_path=top_path,
            known_frame_width_mm=known_frame_width_mm,
            calibration=Calibration.model_validate_json(calibration_json) if calibration_json else None,
        )
        result["job_id"] = job_id
        asset_access.record(OUTPUT_DIR, f"{job_id}.glb", user["id"], result["template"], library.production_names())
        result["preview_url"] = f"/api/preview/{job_id}.glb"
        result["download_url"] = f"/api/output/{job_id}.glb" if user["role"] == "owner" else None
        result["created_by"] = user["username"]
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Eyewear processing failed") from exc
    finally:
        import shutil as _shutil

        _shutil.rmtree(work_dir, ignore_errors=True)


@app.post("/api/deform/multi-view")
async def deform_from_multiple_images(
    images: list[UploadFile] = File(..., description="List of 2–8 product images from multiple view angles"),
    color: str = Form("#d9a7a2"),
    template: str | None = Form(None),
    known_frame_width_mm: float | None = Form(None, gt=0),
    calibration_json: str | None = Form(None),
    user: dict = Depends(require_roles("owner", "editor", "operator")),
):
    """Upload multiple product images, classify views, fuse measurements, deform template, and export GLB."""
    job_id = uuid.uuid4().hex[:12]
    work_dir = OUTPUT_DIR / f"_upload_multi_{job_id}"
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        image_paths = []
        if len(images) > 8:
            raise ValueError("Maximum 8 images allowed per request")
        for i, file in enumerate(images):
            if not file.filename:
                continue
            file_bytes = await _read_product_image(file)
            if not file_bytes:
                continue
            suffix = Path(file.filename).suffix or ".jpg"
            if suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                suffix = ".jpg"
            file_path = work_dir / f"image_{i}{suffix}"
            file_path.write_bytes(file_bytes)
            image_paths.append(file_path)

        if not image_paths:
            raise ValueError("No non-empty images uploaded. Please select 4–5 product photos of the glasses.")
        if len(image_paths) < 2:
            raise ValueError(
                f"Only {len(image_paths)} image received. Multi-view needs at least 2 images "
                "(front + side or angle). For best results upload 4–5 views."
            )
        if len(image_paths) > 8:
            raise ValueError("Maximum 8 images allowed per request.")

        out_path = OUTPUT_DIR / f"{job_id}.glb"
        result = await run_generation(pipeline.run_from_multiple_images,
            image_paths,
            out_path,
            color=color,
            known_frame_width_mm=known_frame_width_mm,
            calibration=Calibration.model_validate_json(calibration_json) if calibration_json else None,
            template_override=template,
        )
        result["job_id"] = job_id
        asset_access.record(OUTPUT_DIR, f"{job_id}.glb", user["id"], result["template"], library.production_names())
        result["preview_url"] = f"/api/preview/{job_id}.glb"
        result["download_url"] = f"/api/output/{job_id}.glb" if user["role"] == "owner" else None
        result["images_used"] = len(image_paths)
        result["created_by"] = user["username"]
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Eyewear processing failed") from exc
    finally:
        import shutil as _shutil

        _shutil.rmtree(work_dir, ignore_errors=True)


@app.post("/api/deform/measurements")
async def deform_from_measurements(
    frame_width: float = Form(...,gt=0),
    lens_width: float = Form(...,gt=0),
    lens_height: float = Form(...,gt=0),
    bridge_width: float = Form(...,gt=0),
    temple_length: float = Form(...,gt=0),
    rim_thickness: float = Form(1.2),
    material: str = Form("metal"),
    shape: str = Form("rectangle"),
    nose_pads: bool = Form(True),
    temple_curve_angle: float = Form(28),
    color: str = Form("#d9a7a2"),
    template: str = Form("rectangle_metal"),
    user: dict = Depends(require_roles("owner", "editor", "operator")),
):
    """Deform template directly from known measurements (no images required)."""
    try:
        measurements = Measurements(
            frame_width=frame_width,
            lens_width=lens_width,
            lens_height=lens_height,
            bridge_width=bridge_width,
            temple_length=temple_length,
            rim_thickness=rim_thickness,
            material=FrameMaterial(material),
            shape=FrameShape(shape),
            nose_pads=nose_pads,
            temple_curve_angle=temple_curve_angle,
            color=color,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job_id = uuid.uuid4().hex[:12]
    out_path = OUTPUT_DIR / f"{job_id}.glb"

    try:
        result = await run_generation(pipeline.run_from_measurements, measurements, out_path, template)
        result["job_id"] = job_id
        asset_access.record(OUTPUT_DIR, f"{job_id}.glb", user["id"], result["template"], library.production_names())
        result["preview_url"] = f"/api/preview/{job_id}.glb"
        result["download_url"] = f"/api/output/{job_id}.glb" if user["role"] == "owner" else None
        result["created_by"] = user["username"]
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/output/{filename}")
def download_output(
    filename: str,
    user: dict = Depends(require_roles("owner", "editor", "operator", "viewer")),
):
    return official_asset(filename, user, download=True)


@app.get("/api/preview/{filename}")
def preview_output(filename: str, user: dict = Depends(get_current_user)):
    return official_asset(filename, user, download=False)


def official_asset(filename, user, download):
    try:
        path = asset_access.resolve(OUTPUT_DIR, filename, user, library.production_names(), download)
    except KeyError:
        raise HTTPException(404, "Unavailable asset")
    return FileResponse(path, media_type="model/gltf-binary", filename=filename if download else None,
                        headers={"Cache-Control": "private, no-store"})


@app.post("/api/review/unified.glb")
@app.post("/api/review/beta.glb", include_in_schema=False)
async def beta_preview(request: Request, images: list[UploadFile] = File(...),
                       user: dict = Depends(require_roles("owner"))):
    """Loopback-only, temporary internal preview. Never register a merchant asset."""
    from tempfile import TemporaryDirectory
    from fastapi.responses import Response
    from backend.pipeline.unified import UnifiedPipeline

    if not local_viewer_enabled(request):
        raise HTTPException(404, "Internal previews are disabled")
    if len(images) not in (4, 5):
        raise HTTPException(400, "Upload four or five product photos")
    folder = OUTPUT_DIR / "internal-review"
    folder.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=folder) as work:
        paths = []
        try:
            for i, upload in enumerate(images):
                path = Path(work) / f"input-{i}"
                path.write_bytes(await _read_product_image(upload))
                paths.append(path)
            glb = Path(work) / "review.glb"
            result = await run_generation(lambda: UnifiedPipeline().run(paths, glb))
            return Response(glb.read_bytes(), media_type="model/gltf-binary",
                            headers={"Cache-Control": "no-store", "X-Jigu-Scope": "uncalibrated-review",
                                     "X-Jigu-Workflow": result["workflow"],
                                     "X-Jigu-Template": result["template"]})
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
