"""Fresh product inference, not a benchmark or 3D reconstruction."""
from pathlib import Path
import shutil
import numpy as np
from PIL import Image
import engine71 as e
import pipeline as p
from engine import sha,dump,route,solve,VIEWS
import model62

def run(package,images,out,overrides=None,device='cpu'):
    package,out=Path(package),Path(out);p.verify(package);images=list(map(Path,images));overrides=[None]*len(images) if overrides is None else overrides
    if not 1<=len(images)<=5 or len(overrides)!=len(images):raise ValueError('Supply 1–5 photographs of the same product and matching optional view overrides')
    if any(x is not None and x not in VIEWS for x in overrides):raise ValueError('Invalid view override')
    m,s,w=p.setup(package,device);out.mkdir(parents=True,exist_ok=False);(out/'uploads').mkdir();rows=[]
    for j,f in enumerate(images):
        i=f'upload_{j+1:02}';dest=out/'uploads'/(i+f.suffix.lower());Image.open(f).verify();shutil.copy2(f,dest);rows.append({'image_id':i,'image':str(dest.relative_to(out)),'image_sha256':sha(dest),'original_sha256':sha(f),'product_group':'user_declared_product'})
    cache=out/'fresh_teachers';p.generate(out,rows,cache,'cpu');results=[]
    for r,v in zip(rows,overrides):
        i=r['image_id'];im=Image.open(out/r['image']).convert('RGB');rgb=np.asarray(im);ri=route(rgb,w,v);ms=[p.mask_load(cache/i/f'gd_{k}.png',rgb.shape[:2]) for k in p.KINDS];student=np.zeros(rgb.shape[:2],bool);v7=None
        if ri['view'] in ('side','oblique'):
            prob=model62.probability(m,s,im,device);student=model62.refine(prob,rgb);v7=solve(rgb,ri,*ms,prob)[0].get('temple_visible_union')
        masks,geo,flags,diag=e.infer(rgb,ri,*ms,student,v7);od=out/'images'/i;od.mkdir(parents=True);files={}
        for k,a in masks.items():
            f=od/(k+'.png');Image.fromarray(a.astype('uint8')*255).save(f);files[k]={'file':f.name,'sha256':sha(f),'pixels':int(a.sum())}
        rec={**r,'route':ri,'geometry':geo,'flags':flags,'adaptive':diag,'mask_files':files};pic=p.overlay(rgb,masks,geo);pic.thumbnail((900,450));pic.save(od/'overlay.jpg');dump(od/'result.json',rec);results.append(rec)
    dump(out/'results.json',results);dump(out/'product_geometry.json',e.product(results));return results
