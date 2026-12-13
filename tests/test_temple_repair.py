import numpy as np
import pytest
import trimesh

from backend.deformer.temple_repair import fit_arm, prepare_arm, separate_pair
from scripts import repair_temples as repair


def test_pair_split_rejects_centerline_geometry():
    with pytest.raises(ValueError, match="disjoint"):
        separate_pair(trimesh.creation.box())


@pytest.mark.parametrize("length", [float("nan"), 0, 300])
def test_invalid_target_is_rejected(length):
    arm = prepare_arm(trimesh.creation.cylinder(radius=2, height=135))
    with pytest.raises(ValueError, match="Unsupported"):
        fit_arm(arm, length)


def test_preserve_source_and_root_and_tip():
    _, scene, target, _ = repair.sources("rectangle_plastic")
    mesh = scene.geometry["LeftTemple"]
    original = mesh.vertices.copy()
    arm = prepare_arm(mesh)
    before = arm.mesh.vertices.copy()
    changed = fit_arm(arm, target)
    np.testing.assert_array_equal(original, mesh.vertices)
    np.testing.assert_array_equal(before, arm.mesh.vertices)
    displacement = changed.mesh.vertices-before
    depth = before[:,2].max()-before[:,2]
    assert np.abs(displacement[depth <= 8]).max() < 1e-7
    assert np.ptp(displacement[depth >= 73],axis=0).max() < 1e-7
    assert changed.measure(128) == pytest.approx(target, abs=1)


@pytest.mark.parametrize("name", [r["name"] for r in repair.read(repair.T/"registry.json")] + ["GT_001"])
def test_serialized_repaired_arms(name, monkeypatch):
    # Review generation explicitly requires a private output directory under the repo.
    from tempfile import TemporaryDirectory
    repair.OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=repair.OUT) as folder:
        monkeypatch.setattr(repair, "OUT", repair.Path(folder))
        result = repair.run_one(name)
        assert result["pair_verdict"] == "PASS", result
        assert result["max_error_mm"] <= 1
        assert not result["production_approved"]
        assert not result["preview"]["hinge_fit_approved"]
        assert result["format"]["errors"] == result["preview"]["format"]["errors"] == 0
        expected = repair.read(repair.REPORT/"results.json")["pairs"]
        record = next(row for row in expected if row["name"] == name)
        assert result["source_sha256"] == record["source_sha256"]
        assert result["target_mm"] == pytest.approx(record["target_mm"])
        if name == "GT_001":
            assert result["sides"]["Left"]["source_side"] == "Right"
        if name in repair.PLACEMENT:
            for side in result["sides"].values():
                assert not side["intersecting_parts"]
                assert .001 < side["min_distance_mm"] <= .1
        if name == "cat_eye_gold":
            for side in result["sides"].values():
                assert side["named_hinge"]["triangles"] == 2
                assert not side["named_hinge"]["contact"]
        if name == "rectangle_plastic":
            pair = repair.prepare_scene(trimesh.load_scene(repair.OUT/(name+".glb"), process=False), scale=1000)
            for mesh in pair.geometry.values():
                assert repair.Arm(mesh, "review").measure(512) == pytest.approx(result["target_mm"], abs=1)
