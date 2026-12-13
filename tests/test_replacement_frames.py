"""Review alternatives must remain isolated from the production registry."""
import json
from types import SimpleNamespace
import pytest
from scripts import replacement_frames as frames

@pytest.mark.parametrize("name",sorted(frames.STYLES))
def test_review_candidate(name,tmp_path,monkeypatch):
    monkeypatch.setattr(frames,'OUT',tmp_path)
    evidence=frames.generate(name)
    assert evidence["checks_passed"] and not evidence["production_approved"]
    assert evidence['glb_sha256']==frames.digest(tmp_path/(name+'.glb'))
    assert (evidence['original_width_mm']!=evidence['target_width_mm']) == (
        name in {'round_wire_metal','rectangle_metal','oversized_clear'})
    for side in ['left','right']:
        if name!='rimless_titanium':
            seat=evidence['measurements'][side+'_seat']
            assert seat['depth_samples']==seat['samples']==256
    assert max(evidence['clearances_mm'].values())<.12

def test_bad_measurement_fails(tmp_path):
    name='acetate_black'
    target=SimpleNamespace(**json.loads((frames.T/(name+'.json')).read_text())['dimensions'])
    scene,rules,pairs=frames.build(name,target)
    path=tmp_path/'bad.glb'
    path.write_bytes(scene.export(file_type='glb'))
    target.lens_width+=2
    with pytest.raises(ValueError,match='lens_width'):frames.validate(path,scene,target,rules,pairs)
