import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.geometry_fitting.imported import (
    ACTIVE,
    SOURCES,
    match_product,
    read_masks,
    reference,
)
from backend.template_library.loader import TemplateLibrary


def test_isolation_and_hashes(tmp_path):
    assert len(SOURCES) == 9
    assert len({r["sha256"] for r in SOURCES.values()}) == 9
    assert set(ACTIVE) == {"glasses1", "glasses2", "khronos"}
    assert not set(ACTIVE).intersection(TemplateLibrary().production_names())
    path = tmp_path / "changed.glb"
    path.write_bytes(b"bad")
    for name in ACTIVE:
        with pytest.raises(ValueError, match="hash"):
            read_masks(name, path)
        with pytest.raises(ValueError, match="deformation"):
            reference(name, {}, 2)
    with pytest.raises(ValueError, match="Unbound"):
        read_masks("aviator", path)


def test_no_double_bridge_guess(tmp_path):
    with pytest.raises(ValueError, match="double-bridge"):
        match_product(None, SimpleNamespace(nose_pads=True), tmp_path)


@pytest.mark.parametrize("name", ACTIVE)
def test_evidence(name):
    base = Path(__file__).resolve().parents[1] / "reports/imported"
    r = json.loads((base / (name + "_0.json")).read_text())
    assert r["review_only"] and not r["commercially_approved"] and not r["vto_approved"]
    assert r["source_sha256"] == SOURCES[name]["sha256"]
    assert len(r["components"]) == 11
    assert len(r["upper_mount_gaps_mm"]) == (0 if name == "glasses1" else 2)
    for side in ("left", "right"):
        assert r["measured_mm"][side + "_hinge_contacts_verified"]
        seat = r["measured_mm"][side + "_seat"]
        assert seat["samples"] == seat["depth_samples"] == 256
    assert all(gap <= 0.1 for gap in r["upper_mount_gaps_mm"])
