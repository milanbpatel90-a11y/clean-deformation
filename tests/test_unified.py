from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from backend.geometry_fitting.profiles import profile
from backend.geometry_fitting.sun import PROFILES
from backend.pipeline import unified as u


def view(value=230):
    image = np.full((60, 120, 3), 250, np.uint8)
    masks = {}
    for x, key in [(10, "right_lens"), (70, "left_lens")]:
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[15:45, x : x + 40] = 255
        masks[key] = mask
        image[mask > 0] = value
    return {
        "image": image,
        "masks": masks,
        "detections": [{"class_name": k, "confidence": 0.95} for k in masks],
    }


def test_one_inference_per_photo_and_front_order(tmp_path, monkeypatch):
    pipeline = u.UnifiedPipeline.__new__(u.UnifiedPipeline)
    seen = []

    def detect(image):
        seen.append(int(image[0, 0, 0]))
        return {"masks": {}, "detections": []}

    pipeline.model = SimpleNamespace(segment_detailed=detect)
    paths = []
    for i in range(4):
        path = tmp_path / f"{i}.png"
        cv2.imwrite(str(path), np.full((20, 20, 3), i, np.uint8))
        paths.append(path)
    monkeypatch.setattr(u, "reconstruct", lambda views, out: len(views))
    assert pipeline.run(paths, tmp_path / "a.glb") == 4 and seen == list(range(4))
    with pytest.raises(ValueError, match="distinct"):
        pipeline.run([paths[0]] * 4, tmp_path / "b.glb")
    assert len(seen) == 4


def test_sunglass_rejection_is_terminal(monkeypatch, tmp_path):
    front = view(70)

    def reject(views, folder, out):
        assert views[0] is front
        raise ValueError("Rejected geometry")

    monkeypatch.setattr(u.sunglasses, "preview", reject)
    monkeypatch.setattr(u.beta, "fit", lambda *args, **kwargs: pytest.fail("retried"))
    with pytest.raises(ValueError, match="Rejected geometry"):
        u.reconstruct(
            [{"masks": {}, "detections": []}] * 3 + [front], tmp_path / "a.glb"
        )


def test_tint_ambiguity():
    sample = view()
    assert not u.tinted(sample)
    sample["image"][sample["masks"]["left_lens"] > 0] = 30
    with pytest.raises(ValueError, match="Inconsistent"):
        u.tinted(sample)


@pytest.mark.parametrize(
    "match,route", [(None, "beta"), ((0.02, "glasses1"), "imported")]
)
def test_eyeglass_routing(match, route, tmp_path, monkeypatch):
    scene = SimpleNamespace(metadata={})
    monkeypatch.setattr(
        u.beta,
        "fit",
        lambda *args, **kwargs: (
            scene,
            SimpleNamespace(nose_pads=False),
            {"template": "beta"},
        ),
    )
    monkeypatch.setattr(u, "match_product", lambda *args, **kwargs: match)

    def export(scene, out, target, name):
        out.write_bytes(b"test")
        return {}

    monkeypatch.setattr(u, "export_review", export)
    assert u.reconstruct([view()] * 4, tmp_path / "a.glb")["workflow"] == route


def test_profiles_pinned():
    for name, spec in PROFILES.items():
        assert len(profile(name, spec[1])) == 2
        with pytest.raises(ValueError):
            profile(name, "changed")


def test_review_api_is_local_owner_only(monkeypatch):
    from fastapi.testclient import TestClient

    from backend import auth
    from backend.api import main

    monkeypatch.setenv("JIGU_LOCAL_VIEWER", "1")
    monkeypatch.setattr(auth, "IS_PRODUCTION", False)
    monkeypatch.setattr(auth, "get_current_user_optional", lambda request: None)
    local = TestClient(
        main.app, base_url="http://127.0.0.1", client=("127.0.0.1", 40000)
    )
    files = [("images", ("sample.jpg", bytes([i]), "image/jpeg")) for i in range(4)]
    url = "/api/review/unified.glb"
    assert local.get("/login?owner=1", follow_redirects=False).status_code == 200
    assert local.post(url, files=files).status_code == 401
    monkeypatch.setitem(
        main.app.dependency_overrides, main.get_current_user, lambda: {"role": "editor"}
    )
    assert local.post(url, files=files).status_code == 403
    monkeypatch.setitem(
        main.app.dependency_overrides, main.get_current_user, lambda: {"role": "owner"}
    )
    assert TestClient(main.app).post(url, files=files).status_code == 404

    def fake(self, paths, dest):
        assert len(paths) == 4
        dest.write_bytes(b"glTF")
        return {"workflow": "beta", "template": "test"}

    monkeypatch.setattr(u.UnifiedPipeline, "__init__", lambda self: None)
    monkeypatch.setattr(u.UnifiedPipeline, "run", fake)
    for path in (url, "/api/review/beta.glb"):
        response = local.post(path, files=files)
        assert response.content == b"glTF"
        assert response.headers["X-Jigu-Workflow"] == "beta"
        assert response.headers["Cache-Control"] == "no-store"
