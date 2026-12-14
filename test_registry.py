"""Smoke tests for the repository's review assets and generator CLI."""
import json

import trimesh

from scripts import generate_template
from template_registry import TemplateBundle, list_templates


def test_review_assets():
    assert "GT_001" in list_templates()
    for template_id in list_templates():
        report = TemplateBundle.load(template_id).validate()
        assert report["valid"], report["errors"]


def test_generate_missing_template_without_overwriting_existing(tmp_path, monkeypatch):
    monkeypatch.setattr(generate_template, "TEMPLATES_DIR", tmp_path)
    generate_template.main()
    metadata = json.loads((tmp_path / "geometric_metal.json").read_text())
    path = tmp_path / metadata["glb_file"]
    scene = trimesh.load_scene(path, process=False)
    assert set(scene.geometry) == set(metadata["parts"])
    assert {"LeftLens", "RightLens", "LeftTemple", "RightTemple", "Bridge"} <= scene.geometry.keys()
    path.write_bytes(b"existing asset")
    generate_template.main()
    assert path.read_bytes() == b"existing asset"


def test_review_digest_rejects_changed_geometry(tmp_path):
    bundle = TemplateBundle.load("GT_001")
    changed = tmp_path / "template.glb"
    changed.write_bytes(bundle.assets["glb"].read_bytes() + b"changed")
    bundle.assets["glb"] = changed
    report = bundle.validate()
    assert not report["valid"]
    assert "Stale glb digest" in report["errors"]
