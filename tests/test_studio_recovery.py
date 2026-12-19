import numpy as np
import pytest

from backend.pipeline import beta, unified

BOXES = [(10, 10, 100, 100), (150, 10, 100, 100)]


def test_bridge_count_and_missing_span():
    fg = np.zeros((130, 260), np.uint8)
    with pytest.raises(ValueError, match="bridge"):
        beta.bridge_bands(fg, BOXES)
    fg[32:37, 110:150] = 255
    assert len(beta.bridge_bands(fg, BOXES)) == 1
    fg[10:13, 110:150] = 255
    assert len(beta.bridge_bands(fg, BOXES)) == 2
    fg[45:48, 110:150] = 255
    with pytest.raises(ValueError, match="bridge"):
        beta.bridge_bands(fg, BOXES)


def test_two_distinct_pad_projections_required():
    fg = np.zeros((130, 260), np.uint8)
    fg[55:75, 110:119] = 255
    with pytest.raises(ValueError, match="projection"):
        beta.nasal_projections(fg, BOXES, 0.5)
    fg[55:75, 141:150] = 255
    pads = beta.nasal_projections(fg, BOXES, 0.5)
    assert len(pads) == 2 and all(p[3] == 20 for p in pads)
    fg[55:75, 110:150] = 255
    with pytest.raises(ValueError, match="projection"):
        beta.nasal_projections(fg, BOXES, 0.5)


def test_studio_export_failure_is_terminal(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(beta, "front_pair", lambda views: (0, BOXES))
    monkeypatch.setattr(unified, "tinted", lambda view: False)

    def fit(views, *, pair, studio=False):
        calls.append(studio)
        if not studio:
            raise beta.StudioCandidate("ambiguous")
        return object(), object(), {"template": "studio"}

    def fail(*args):
        raise ValueError("invalid geometry")

    monkeypatch.setattr(beta, "fit", fit)
    monkeypatch.setattr(unified, "export_review", fail)
    with pytest.raises(ValueError, match="invalid geometry"):
        unified.reconstruct([{}], tmp_path / "out.glb")
    assert calls == [False, True]
