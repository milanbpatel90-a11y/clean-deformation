"""Experimental third-view check, never used to certify cameras or anatomical identity."""
from v8 import *
from scipy.optimize import least_squares
from solver73 import project,chamfer,resample

def aperture_pairs(o):
 mask=o['mask'];x0,y0,x1,y1=o['box'];w=x1-x0;h=y1-y0;c,hi=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE);out=[]
 if hi is None:return []
 for i,p in enumerate(c):
  if hi[0,i,3]<0:continue
  x,y,pw,ph=cv2.boundingRect(p);area=cv2.contourArea(p)
  if pw<.08*w or pw>.55*w or ph<.28*h or area<.013*w*h:continue
  q=cv2.convexHull(p).reshape(-1,2).astype(float)
  if len(q)<7 or area/max(1,cv2.contourArea(q.astype('float32')))<.60:continue
  out.append(q)
 pairs=[]
 for p,q in itertools.combinations(out,2):
  p,q=sorted([p,q],key=lambda v:v.mean(0)[0]);gap=q[:,0].min()-p[:,0].max();span=q[:,0].max()-p[:,0].min();
  if gap<-.02*w or gap>.23*w or span<.30*w or abs(p[:,1].mean()-q[:,1].mean())>.5*h:continue
  pairs.append((cv2.contourArea(p.astype('float32'))+cv2.contourArea(q.astype('float32')),[p,q]))
 return [p for _,p in sorted(pairs,key=lambda x:x[0],reverse=True)[:2]]

def hypotheses(lenses,o):
 out=[];x0,y0,x1,y1=o['box'];norm=x1-x0;origin=np.array([x0,y0]);
 for pair in aperture_pairs(o):
  obs=[resample((p-origin)/norm,40,True) for p in pair];allxy=np.vstack(obs);cen=allxy.mean(0);span=np.ptp(allxy[:,0]);
  for sign in [-1,1]:
   def f(p):
    res=[]
    for xyz,t in zip(lenses,obs):
     q=project(xyz,p);h=q[ConvexHull(q).vertices];res.extend(chamfer(resample(h,40,True),t))
    return np.array(res)
   # bounded weak-perspective fit; both yaw signs retained, no calibrated solution.
   lo=[-.6,-1.30 if sign<0 else .25,-.55,-2,-.5,-.5];hi=[.6,-.25 if sign<0 else 1.30,.55,1.0,1.5,1.5];p0=np.clip([0,.6*sign,0,np.log(max(.15,span/.85)),*cen],np.array(lo)+1e-6,np.array(hi)-1e-6)
   try:
    opt=least_squares(f,p0,bounds=(lo,hi),max_nfev=45,loss='soft_l1',f_scale=.012);r=f(opt.x);out.append({'yaw_sign':sign,'camera_hypothesis':opt.x.tolist(),'rms_fraction_image_foreground_width':float(np.sqrt(np.mean(r*r))),'converged':bool(opt.success)})
   except (ValueError,RuntimeError):continue
 return sorted(out,key=lambda r:r['rms_fraction_image_foreground_width'])

def run(root):
 root=Path(root);refs={r['image_id']+'.jpg':r['view_index'] for r in csv.DictReader((root/'verified.csv').open())};rows=[];s=json.loads((root/'refined/summary.json').read_text())
 for r in s['results']:
  path=root/'refined'/r['product_group'].replace('/','_')/'diagnostic.glb';m=trimesh.load(path,force='scene');names=sorted(['LeftLens','RightLens'],key=lambda n:m.geometry[n].vertices[:,0].mean());lenses=[m.geometry[n].vertices.copy() for n in names];allv=np.vstack(lenses);o=allv.mean(0);w=np.ptp(allv[:,0]);lenses=[(p-o)*[1,-1,-1]/w for p in lenses];candidates=[]
  for inp in r['inputs']:
   n=inp['name'];
   if n in [r['front'],r['side']]:continue
   try:hs=hypotheses(lenses,observe(root/'fresh'/n))
   except ValueError:hs=[]
   if hs:candidates.append({'view':n,'hypotheses':hs})
  candidates.sort(key=lambda x:x['hypotheses'][0]['rms_fraction_image_foreground_width']);best=candidates[0] if candidates else None;ok=bool(best and best['hypotheses'][0]['converged'] and best['hypotheses'][0]['rms_fraction_image_foreground_width']<.04);rows.append({'group':r['product_group'],'candidates':candidates,'low_residual_hypothesis':ok,'selected_view':best['view'] if ok else None,'catalog_oblique_match':bool(ok and refs[best['view']]=='1'),'calibration_verified':False,'geometry_changed':False});print(r['product_group'],ok,best['view'] if best else None,flush=True)
 write(root/'refined/oblique_checks.json',{'products':len(rows),'low_residual_hypotheses':sum(x['low_residual_hypothesis'] for x in rows),'catalog_oblique_matches':sum(x['catalog_oblique_match'] for x in rows),'note':'Post-fit lens-only weak-perspective projection. May select rear view. No verified camera, no anatomy, no change to GLB. Not independent ground truth.', 'results':rows})
if __name__=='__main__':
 import sys;run(sys.argv[1] if len(sys.argv)>1 else '.')
