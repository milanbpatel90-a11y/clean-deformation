"""Experimental structure-aware ranking, clearance repair and optional semantic YOLO adapter."""
from v82 import *
import v82,v81,v8,inspect
from bridge82 import candidate_bridge
from contour75 import ranking as shape_rank
NAMES=['background','left_lens','right_lens','left_rim','right_rim','bridge','left_temple','right_temple','left_hinge','right_hinge','left_nose_pad','right_nose_pad']
def structure(front):
 p=front['pair'];span=np.ptp(np.vstack(p['polys'])[:,0]);m=front['mask'];h,w=m.shape;vals=[];upper=[];lower=[]
 if p['source']=='opaque_lobe_gradient_inset':return {'construction':'uncertain','ratio':float(np.median(p['rim_inset_px']))/span,'source':'opaque inset weak prior','support':0}
 for poly in p['polys']:
  c=center(poly);rr=radial(poly,c)
  for angle,r in zip(THETA,rr):
   d=np.array([np.cos(angle),np.sin(angle)])
   if abs(d[1])<.45:continue
   ts=np.arange(-1.5,max(5,min(55,span*.10)),.75);xy=np.rint(c+(r+ts)[:,None]*d).astype(int);good=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h);on=np.zeros(len(ts),bool);on[good]=m[xy[good,1],xy[good,0]]>0;start=np.flatnonzero(on&(ts<=3))
   if not len(start):continue
   j=start[0];stop=next((i for i in range(j+1,len(ts)-3) if not on[i:i+3].any()),None)
   if stop is None:continue
   val=max(0,ts[stop])/span;vals.append(val);(upper if d[1]<0 else lower).append(val)
 if len(vals)<50:return {'construction':'uncertain','ratio':None,'source':'insufficient radial evidence','support':len(vals)}
 r=float(np.median(vals));up=float(np.median(upper)) if upper else 0;low=float(np.median(lower)) if lower else 0;ul=up/max(low,.0001);c='thin_full_rim_prior' if r<.006 else 'thick_full_rim_prior' if r>.013 else 'uncertain'
 if ul>3 and up>.012:c='asymmetric_rim_review'
 return {'construction':c,'ratio':r,'support':len(vals),'source':'visible aperture radial foreground','upper_lower_ratio':ul}
def template_family(a):
 s=a.registry()['lens_span'];r=float(np.mean([(np.ptp(a.mesh[t+'Rim'][0][:,1])-np.ptp(a.mesh[t+'Lens'][0][:,1]))/2 for t in ['Left','Right']])/s);return ('thick_full_rim_prior' if r>.009 else 'thin_full_rim_prior'),r
def construction_rank(a,pol,e):
 raw=shape_rank(a,pol);fam,ratio=template_family(a);r=e['ratio'];typ=e['construction'];pen=0 if r is None else min(.025,.009*abs(np.log(max(r,.002)/max(ratio,.002))))
 if typ in ('thin_full_rim_prior','thick_full_rim_prior') and fam!=typ:pen+=.025
 if typ=='asymmetric_rim_review' and a.path.stem!='browline_acetate':pen+=.01
 if e['source'].startswith('opaque'):pen*=.35
 return raw+pen
def clearance_widths(front,poly,all_xy,default,method):
 widths,cov=method(front,poly,all_xy,default);c=poly.mean(0);dr=poly-c;dr/=np.linalg.norm(dr,axis=1)[:,None];half=len(all_xy)//2; halves=[all_xy[:half],all_xy[half:]];other=max(halves,key=lambda x:abs(x[:,0].mean()-c[0]));sign=np.sign(c[0]-other[:,0].mean());boundary=(float(np.min(sign*poly[:,0]))+float(np.max(sign*other[:,0])))/2;gap=float(np.min(sign*poly[:,0])-np.max(sign*other[:,0]))
 if gap<=.5:raise ValueError('insufficient inter-lens clearance')
 toward=-sign*dr[:,0];avail=sign*poly[:,0]-boundary-.10;cap=np.full(len(poly),np.inf);j=toward>1e-8;cap[j]=avail[j]/toward[j];widths=np.minimum(widths,cap)
 if widths.min()<.12:raise ValueError('rim clearance too small')
 return widths,cov
_src=inspect.getsource(v8.native_parts).replace('def native_parts(', 'def native_clearance(').replace("if bridge is None:raise ValueError('bridge cannot clear lenses while attaching both rims')", "if bridge is None:\n  if front is None:raise ValueError('bridge cannot clear lenses while attaching both rims')\n  provisional=dict(parts,Bridge=mesh(base,f));best,_=candidate_bridge(provisional,front)\n  if best is None:raise ValueError('bridge silhouette fallback failed')\n  bridge=best[1]")
_env={**vars(v8),'candidate_bridge':candidate_bridge};exec(compile(_src,'<native_clearance_v83>','exec'),_env);_native=_env['native_clearance']
def make_native(a,q,h,profile,front):
 errors=[];candidates=[]
 for meth in [v81.ORIGINAL_RIM,v81.endpiece_rim]:
  try:
   _env['rim_width_from_pixels']=lambda f,p,xy,d:clearance_widths(f,p,xy,d,meth);result=_native(a,q,h,profile,front)
   if v81.safe_parts(result[0]):candidates.append((v81.proxy_parts(result[0],front),result))
   else:errors.append('clearance candidate failed mesh/attachment gate')
  except (ValueError,AssertionError) as e:errors.append(str(e))
 if not candidates:raise ValueError('; '.join(errors))
 parts,mats,pivots,details=max(candidates,key=lambda x:x[0])[1]
 if profile.get('two_band_fraction',1)>=.75 and np.max(abs(np.diff(np.asarray(profile['projected_paths_normalized']),axis=0)))>=.015:
  try:
   cand=dict(parts);dd={}
   for s,i in [('Left',0),('Right',1)]:cand[s+'Temple'],dd[s]=v82.temple_trial(a,pivots,profile,s,i)
   if v81.safe_parts(cand):
    parts=cand
    for s in dd:details[s].update(dd[s],shared_projected_profile=False)
  except (ValueError,AssertionError):pass
 for s in details:details[s]['v83_clearance_gate']=True
 return parts,mats,pivots,details
class ComponentYOLO:
 def __init__(self,weights,device='cpu'):
  from ultralytics import YOLO
  self.model=YOLO(str(weights));self.device=device;names=self.model.names
  if self.model.task!='semantic' or [names[i] for i in range(len(names))]!=NAMES:raise ValueError('checkpoint must match exact 12-channel semantic schema')
  self.hash=sha(weights)
 def predict(self,im):
  r=self.model.predict(im,imgsz=1024,device=self.device,verbose=False)[0]
  if r.semantic_mask is None:raise ValueError('missing semantic mask')
  m=r.semantic_mask.data.cpu().numpy().squeeze()
  if m.ndim!=2 or not np.isin(m,np.arange(12)).all():raise ValueError('invalid mask IDs')
  return cv2.resize(m.astype('uint8'),(im.shape[1],im.shape[0]),interpolation=cv2.INTER_NEAREST)
def yolo_lens_pair(obs,m):
 polys=[]
 for cls in [1,2]:
  cs,_=cv2.findContours((m==cls).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
  if not cs:return None
  p=max(cs,key=cv2.contourArea);area=cv2.contourArea(p);x,y,w,h=cv2.boundingRect(p);q=cv2.convexHull(p).reshape(-1,2).astype(float)
  if len(q)<8 or area<100 or area/(w*h)<.5:return None
  polys.append(q)
 polys.sort(key=lambda p:center(p)[0]);x0,y0,x1,y1=obs['box'];w=x1-x0;h=y1-y0;a,b=polys;gap=b[:,0].min()-a[:,0].max();span=np.ptp(np.vstack(polys)[:,0]);rat=min(np.ptp(a[:,0]),np.ptp(b[:,0]))/max(np.ptp(a[:,0]),np.ptp(b[:,0]))
 if not (.015*w<gap<.26*w and span>.68*w and rat>.62 and abs(center(a)[1]-center(b)[1])<.22*h):return None
 return polys
def reconstruct83(paths,templates,out,ai,declared_front=None,declared_side=None,yolo=None,declared_structure=None,rank_policy="legacy"):
 
 if declared_structure not in (None,"thin_full_rim_prior","thick_full_rim_prior"):raise ValueError("unsupported construction; request manual model")
 if declared_structure:templates=[a for a in templates if template_family(a)[0]==declared_structure]
 v82.GUIDE=declared_front;v82.FLAGS={};v82.EVIDENCE=[];v81.AI=ai;v81.CURRENT=None;rec={};orig=(v8.observe,v8.classify,v8.ranking,v8.native_parts,v8.patch_export)
 def observe(p):
  o=v81.observe81(p)
  if yolo is not None:o['yolo_mask']=yolo.predict(o['image'])
  return o
 def classify(obs):
  f,s,p,other=v82.classify82(obs)
  if declared_side:
   s=next((o for o in obs if Path(o['path']).name==declared_side),None)
   if s is None or s is f or s.get('pair'):raise ValueError('declared side lacks valid side evidence')
   
   try:p=v81.side81(s)
   except ValueError:p=side_distinct83(s)
   v82.FLAGS['side_flipped']=p['flipped'];other=[(o['path'],'unresolved') for o in obs if o is not f and o is not s]
  rec['structure_evidence']=structure(f)
  if yolo is not None:
   pair=yolo_lens_pair(f,f['yolo_mask']);rec['yolo_lens_geometry_used']=pair is not None
   if pair is not None:f['pair']['polys']=pair
  return f,s,p,other
 v8.observe=observe;v8.classify=classify;v8.ranking=(lambda a,p:construction_rank(a,p,rec['structure_evidence'])) if rank_policy=="experimental" else v81.rank81;v8.native_parts=make_native;v8.patch_export=v82.patch82
 try:
  r=v8.reconstruct(paths,templates,out,max_templates=len(templates));r.update(rec,view_evidence=v82.EVIDENCE,view_decision=v82.FLAGS.copy(),declared_front=declared_front,declared_side=declared_side,declared_structure=declared_structure,rank_policy=rank_policy,yolo_checkpoint_sha256=yolo.hash if yolo else None,production_ready=False);write(Path(out)/'report.json',r);return r
 finally:v8.observe,v8.classify,v8.ranking,v8.native_parts,v8.patch_export=orig

def side_distinct83(o):
 """Recover only the jointly visible interval; do not duplicate a disappearing track."""
 x0,y0,x1,y1=o['box'];m=o['mask'][y0:y1,x0:x1];ai=o['ai_mask'][y0:y1,x0:x1];h,w=m.shape;n=max(3,int(w*.19));flip=np.count_nonzero(m[:,-n:])>np.count_nonzero(m[:,:n]);m=m[:,::-1] if flip else m;ai=ai[:,::-1] if flip else ai;f=(m>0)&(cv2.dilate(ai,np.ones((3,3),np.uint8))>0);xs=[];aa=[];bb=[];wid=[]
 for x in range(int(w*.32),int(w*.96)):
  ys=np.flatnonzero(f[:,x]);runs=np.split(ys,np.where(np.diff(ys)>3)[0]+1);runs=[r for r in runs if 2<=len(r)<h*.34]
  if len(runs)!=2 or runs[1][0]-runs[0][-1]<max(3,h*.025):continue
  a,b=runs;xs.append(x);aa.append(float(a.mean()));bb.append(float(b.mean()));wid.append([float(len(a)),float(len(b))])
 if len(xs)<35:raise ValueError('insufficient distinct tracks')
 # largest contiguous interval; never interpolate across large missing sections
 chunks=np.split(np.arange(len(xs)),np.flatnonzero(np.diff(xs)>max(5,w*.025))+1);ix=max(chunks,key=len);xs=np.asarray(xs)[ix];ys=np.asarray([aa,bb])[:,ix];wid=np.asarray(wid)[ix];span=xs[-1]-xs[0];coverage=len(xs)/(span+1)
 if span<.40*w or coverage<.75:raise ValueError('distinct side interval too short')
 t=(xs-xs[0])/span;u=np.linspace(0,1,33);paths=np.array([cv2.GaussianBlur(np.interp(u,t,median_filter(a,size=7)).reshape(1,-1),(5,1),0).ravel() for a in ys]);drop=(paths[:,-1]-paths[:,0])/span
 if np.any(drop<-.12) or np.any(drop>.65):raise ValueError('distinct side curvature outside safe range')
 return {'coverage':float(coverage),'x':xs.tolist(),'ys':ys.tolist(),'widths':wid.tolist(),'flipped':bool(flip),'drop_ratio':drop.tolist(),'projected_paths_normalized':((paths-paths[:,:1])/span).tolist(),'observed_x_fraction':[float(xs[0]/w),float(xs[-1]/w)],'identity_verified':False,'method':'V83_distinct_interval_guided','two_band_fraction':1.,'unobserved_tip_geometry':'template prior, not recovered'}
