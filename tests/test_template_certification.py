import pytest

from scripts.audit_templates import OUT, certificate, read


def test_geometry_record_matches_bundle_and_evidence():
    report = read(OUT / "browline_geometry.json")
    cases = read(OUT / "engineering.json")["browline_orange"]
    assert report == certificate(cases)
    assert report["geometry_verdict"] == "PASS"
    assert report["cases"] == 14 and report["negative_probes"] == 12
    assert report["production_approved"] is False


@pytest.mark.parametrize("change", ["missing", "geometry", "rejection", "angle", "drift", "warning"])
def test_invalid_evidence_never_qualifies(change):
    record = read(OUT / "engineering.json")["browline_orange"]
    case = record["discrete"][0]
    if change == "missing":
        record["discrete"].pop()
    elif change == "geometry":
        record["source"] = "changed"
    elif change == "rejection":
        record["outside_range"][0]["rejected"] = False
    elif change == "angle":
        case["target_mm_degrees"]["temple_curve_angle"] += 1
    elif change == "drift":
        case["absolute_errors_mm"]["left_hinge_drift"] = .301
    else:
        case["format"]["warnings"] = 1
    assert certificate(record)["geometry_verdict"] == "HOLD"
