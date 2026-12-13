import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import auth
from backend.api import main, asset_access
from backend.models import Measurements
from backend.template_library.loader import TemplateLibrary
from backend.template_matching.template_matcher import supported_configuration


def test_readiness_is_separate_from_liveness(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)
    client = TestClient(main.app)
    monkeypatch.setattr(main.library, "production_names", lambda: [])
    assert client.get("/api/health").status_code == 200
    response = client.get("/api/ready")
    assert response.status_code == 503
    assert response.json()["blockers"] == ["no_approved_template"]
    assert str(tmp_path) not in response.text
    monkeypatch.setattr(main.library, "production_names", lambda: ["fixture"])
    assert client.get("/api/ready").status_code == 200
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path / "missing")
    assert client.get("/api/ready").json()["blockers"] == ["output_unavailable"]


def test_broken_registry(monkeypatch):
    def broken():
        raise ValueError("internal path")
    monkeypatch.setattr(main.library, "production_names", broken)
    response = TestClient(main.app).get("/api/ready")
    assert response.status_code == 503
    assert response.json()["blockers"] == ["invalid_template_registry"]


def test_scope_constraints():
    t = TemplateLibrary().load("browline_orange")
    spec = json.loads(Path(t.glb_path).with_name("descriptor.json").read_text())
    for row in spec["verified_configurations"]:
        m = Measurements(**(t.dimensions.model_dump() | row), shape=t.shape, material=t.material)
        assert supported_configuration(t, spec, m)
    for update in [dict(frame_width=141.123), dict(ear_bend_delta=1), dict(nose_pads=False),
                   dict(nose_pad_angle=17), dict(rim_thickness=2.71)]:
        assert not supported_configuration(t, spec, m.model_copy(update=update))
    for broken in [None, [], [{}], [dict(frame_width=m.frame_width)]]:
        assert not supported_configuration(t, dict(spec, verified_configurations=broken), m)
    assert not supported_configuration(t, {}, m)
    assert not supported_configuration(t, spec, None)


def test_local_mode_never_grants_production_access(monkeypatch):
    from starlette.requests import Request
    request = Request({"type":"http", "method":"GET", "path":"/", "scheme":"http",
                       "headers":[(b"host",b"localhost")], "client":("127.0.0.1",1234)})
    monkeypatch.setenv("JIGU_LOCAL_VIEWER","1")
    monkeypatch.setattr(auth, "IS_PRODUCTION", True)
    assert not auth.local_viewer_enabled(request)


def test_owner_download_and_revocation(tmp_path):
    filename = "000000000001.glb"
    path = tmp_path / filename
    path.write_bytes(b"review fixture")
    asset_access.record(tmp_path, filename, 7, "fixture", ["fixture"])
    viewer = {"id":7, "role":"viewer"}
    owner = {"id":1, "role":"owner"}
    assert asset_access.resolve(tmp_path,filename,viewer,["fixture"],False)==path
    assert asset_access.resolve(tmp_path,filename,owner,["fixture"],True)==path
    for user,allowed,download in [(viewer,["fixture"],True), (dict(viewer,id=9),["fixture"],False),
                                  (owner,[],True)]:
        with pytest.raises(KeyError):
            asset_access.resolve(tmp_path,filename,user,allowed,download)
    path.write_bytes(b"changed")
    with pytest.raises(KeyError):
        asset_access.resolve(tmp_path,filename,owner,["fixture"],True)
