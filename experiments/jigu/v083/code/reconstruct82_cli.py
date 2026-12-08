"""Diagnostic reconstruction of a user-supplied set; explicit front confirmation is optional."""
from v82 import *
from infer81 import TempleAI
import argparse
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('images',nargs='+');p.add_argument('--front',help='Filename of merchant-confirmed front image');p.add_argument('--output',required=True);a=p.parse_args();root=Path(__file__).resolve().parents[1];assert 3<=len(a.images)<=6;assert len({Path(x).name for x in a.images})==len(a.images),'duplicate filenames';out=Path(a.output);assert not out.exists() or not any(out.iterdir()),'use an empty output directory';ai=TempleAI(root);assets=[Asset(x) for x in sorted((root/'templates').glob('*.glb'))];r=reconstruct82(a.images,assets,out,ai,a.front);r['AI_observations']=ai.records;write(out/'report.json',r);print(r['status'],r.get('reason',''));print('Diagnostic only; side-track identities and physical scale not verified. Batch stage-two bridge refinement is separate.')
