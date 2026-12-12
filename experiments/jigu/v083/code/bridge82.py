"""Second bridge candidate: extract the observed inter-rim silhouette and extrude with template depth prior."""
from v82 import *
import v82
from shapely import Polygon, constrained_delaunay_triangles
from audit8 import unpack
from validate75 import screen
from concurrent.futures import ProcessPoolExecutor

def raster(g,k,off,shape):
 m=np.zeros(shape,np.uint8);v=g.vertices[:,:2].copy();v[:,1]*=-1;xy=np.rint(v*k+off).astype('int32')
 for f in g.faces:cv2.fillConvexPoly(m,xy[f],1)
 return m

def solid_polygon(p,z0,z1):
 if not p.is_valid or p.area<.3:raise ValueError('invalid bridge silhouette')
 ring=np.array(p.exterior.coords[:-1]);tri=constrained_delaunay_triangles(p);v=[];f=[]
 for t in tri.geoms:
  a=np.array(t.exterior.coords[:-1]);n=len(v);v.extend(np.c_[a,np.full(3,z0)]);v.extend(np.c_[a,np.full(3,z1)]);f.extend([[n,n+2,n+1],[n+3,n+4,n+5]])
 for i in range(len(ring)):
  a=ring[i];b=ring[(i+1)%len(ring)];n=len(v);v.extend([[*a,z0],[*b,z0],[*b,z1],[*a,z1]]);f.extend([[n,n+1,n+2],[n,n+2,n+3]])
 return mesh(v,f)

def candidate_bridge(parts,front):
 k,off=projection(parts,front);shape=front['mask'].shape;left=raster(parts['RightRim'],k,off,shape);right=raster(parts['LeftRim'],k,off,shape);lens=np.maximum(raster(parts['RightLens'],k,off,shape),raster(parts['LeftLens'],k,off,shape));mid=int(round(off[0]));oldb=parts['Bridge'];old_proxy=old.proxy_parts(parts,front);best=None;records=[]
 for overlap in [2,3,4]:
  cut=np.zeros(shape,np.uint8)
  for y in range(shape[0]):
   l=np.flatnonzero(left[y,:mid]);r=np.flatnonzero(right[y,mid:])+mid
   if not len(l) or not len(r):continue
   x0=max(0,l[-1]-overlap);x1=min(shape[1],r[0]+overlap+1)
   if x1-x0>k*45:continue
   cut[y,x0:x1]=front['mask'][y,x0:x1]
  cut[lens>0]=0
  cs,_=cv2.findContours(cut,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
  cs=sorted([c for c in cs if cv2.contourArea(c)>k*k*.6 and cv2.boundingRect(c)[0]<mid<cv2.boundingRect(c)[0]+cv2.boundingRect(c)[2]],key=cv2.contourArea,reverse=True)[:3]
  for c in cs:
   c=cv2.approxPolyDP(c,.8,True).reshape(-1,2);xy=(c-off)/k;xy[:,1]*=-1;p=Polygon(xy)
   try:
    trial=solid_polygon(p,oldb.bounds[0,2],oldb.bounds[1,2]);cand=dict(parts,Bridge=trial);score=old.proxy_parts(cand,front)
    if score<old_proxy+.001:continue
    if screen(trial.vertices,trial.faces)['nonadjacent_intersect_or_touch_pairs']:continue
    if any(cross_screen(trial,g)[0] for n,g in parts.items() if n not in ['Bridge','LeftRim','RightRim']):continue
    if not all(cross_screen(trial,parts[s+'Rim'])[0] for s in ['Left','Right']):continue
    if best is None or score>best[0]:best=(score,trial,cut)
   except (ValueError,AssertionError):continue
 return best,old_proxy

def process(args):
 root,d=args;root=Path(root);d=Path(d);r=json.loads((d/'report.json').read_text());p=d/'diagnostic.glb';rec={'selected':False,'reason':'not an export'}
 if r['status']!='diagnostic_export':return rec
 if (d/'bridge_v82_stage2.json').exists():return json.loads((d/'bridge_v82_stage2.json').read_text())
 frontpath=next(q for q in root.glob('*/'+r['front']) if q.parent.name in ['fresh','additional','novel']);sidepath=next(q for q in root.glob('*/'+r['side']) if q.parent.name in ['fresh','additional','novel']);front=old.ORIGINAL_OBSERVE(frontpath);side=old.ORIGINAL_OBSERVE(sidepath)
 for o,q in [(front,frontpath),(side,sidepath)]:
  m=root/'cached_masks'/(q.stem+'.png');m=m if m.exists() else root/'ai_masks'/(q.stem+'.png');o['ai_mask']=cv2.imread(str(m),0)//255
 front['pair']=front['pair'] or opaque_pair(front);sc=trimesh.load(p,force='scene');parts={k:trimesh.Trimesh(v.vertices*1000,v.faces,process=False) for k,v in sc.geometry.items()};best,before=candidate_bridge(parts,front);rec={'selected':False,'before_proxy':before,'reason':'no improving silhouette candidate with valid attachments'}
 if best:
  score,trial,cut=best;parts['Bridge']=trial;screen0=validate(parts)
  if old.safe_parts(parts):
   a=Asset(root/'templates'/(r['selected_template']+'.glb'));mats={n:a.mesh[n][2]['material'] for n in parts};meta=r['fit_metadata'];pivots={s:(np.array(meta['hinge_'+s.lower()+'_m'])*1000).tolist() for s in ['Left','Right']};tmp=d/'bridge_candidate';tmp.mkdir(exist_ok=True);dest=tmp/'diagnostic.glb';export(a,parts,mats,pivots,dest);v82.FLAGS=r['view_decision'];new=patch82(dest,a,parts,pivots,front,side,r['front_width_mm_assumed']);assert len(trimesh.load(dest,force='scene').geometry)==9;import shutil
   shutil.copy2(p,d/'pre_bridge.glb');shutil.copy2(d/'diagnostic.fit.json',d/'pre_bridge.fit.json');shutil.copy2(dest,p);shutil.copy2(tmp/'diagnostic.fit.json',d/'diagnostic.fit.json');
   for f in ['front_component_labels.png','side_AI_temple.png','component_legend.json']:shutil.copy2(tmp/f,d/f)
   shutil.rmtree(tmp);cv2.imwrite(str(d/'bridge_silhouette.png'),cut*255);rec.update(selected=True,after_proxy=score,reason='improved fitting-image proxy and passed full mesh gates',screen=screen0);r['fit_metadata']=new;r['vertices']=sum(len(g.vertices) for g in parts.values());r['triangles']=sum(len(g.faces) for g in parts.values());r['bridge_stage2']=rec;write(d/'report.json',r)
 write(d/'bridge_v82_stage2.json',rec);return rec

def main():
 import sys
 root=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve();ds=[p.parent for p in sorted((root/'v82_report').glob('*/report.json'))];jobs=[(root,d) for d in ds if json.loads((d/'report.json').read_text()).get('status')=='diagnostic_export'];
 with ProcessPoolExecutor(max_workers=3) as pool:
  for d,r in zip([j[1] for j in jobs],pool.map(process,jobs)):print(d.name,r.get('selected'),r.get('before_proxy'),r.get('after_proxy'),flush=True)
 s=json.loads((root/'v82_report/summary.json').read_text());s['results']=[json.loads((root/'v82_report'/r['product_group'].replace('/','_')/'report.json').read_text()) for r in s['results']];write(root/'v82_report/summary.json',s)
if __name__=='__main__':main()
