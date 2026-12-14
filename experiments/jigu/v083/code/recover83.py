"""Explicit guided regression for two historical rejections; not automatic success."""
from v83 import *
from benchmark82 import CachedAI
import sys

def main(root):
 root=Path(root);ai=CachedAI(root);assets=[Asset(p) for p in sorted((root/'templates').glob('*.glb'))];cv2.setNumThreads(1);import torch;torch.set_num_threads(1);rows=[]
 for group,start in [('173_luspl00930',589),('214_luspl00885',613)]:
  paths=[root/'novel'/f'real_{i:06}.jpg' for i in range(start,start+4)];out=root/'v83_report'/group/'guided_thick';r=reconstruct83(paths,assets,out,ai,declared_front=paths[0].name,declared_side=paths[2].name,declared_structure='thick_full_rim_prior',rank_policy='experimental');rows.append({'product':group,'status':r['status'],'template':r.get('selected_template'),'reason':r.get('reason'),'mode':'catalog front/side + assistant visual thick-rim prior; confirmation simulation','side_method':r.get('side_profile',{}).get('method'),'production_ready':False});print(rows[-1],flush=True)
 write(root/'v83_report/guided_recovery.json',rows)
if __name__=='__main__':main(Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve())
