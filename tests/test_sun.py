import numpy as np
import pytest
from backend.geometry_fitting.sun import load, target, PROFILES
from backend.template_library.loader import TemplateLibrary
from scripts.sun_preview import clean_lens


def test_sun_isolation():
    assert not set(PROFILES).intersection(TemplateLibrary().production_names())
    for _, _, _, (w, h, g, t) in PROFILES.values():
        for d in [-1, 0, 1]:
            assert not target((w + d, h + 0.5 * d, g, t)).nose_pads


def test_lens_fragment():
    mask = np.zeros((100, 100), np.uint8)
    mask[10:90, 10:90] = 255
    mask[0, 0] = 255
    assert np.count_nonzero(clean_lens(mask)) == 6400
    mask[0, :50] = 255
    with pytest.raises(ValueError):
        clean_lens(mask)


def test_unknown_source(tmp_path):
    (tmp_path / "round.glb").write_bytes(b"wrong")
    with pytest.raises(ValueError):
        load("round", tmp_path)


def test_invalid_size():
    with pytest.raises(ValueError):
        target((65, 41, 18, 3))
