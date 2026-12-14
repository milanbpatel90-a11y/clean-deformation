"""V8 experimental catalog-photo reconstruction. No SKU seeds, no trusted metric scale.
Input photos must be same product, near-white studio background, open temples.
View labels are never used by reconstruct(); evaluator uses them after prediction.
"""
from pathlib import Path
import csv, json, hashlib, itertools, struct, math, copy
import cv2, numpy as np, trimesh
from scipy.spatial import ConvexHull
from scipy.interpolate import PchipInterpolator
from contour75 import Asset, Warp, ranking, lens_names, radial, center, THETA, ious, dimensions, checks
from mesh76 import mesh, rings_surface, tube, hinge_union, validate, export, cross_screen
from solver73 import resample

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,o):Path(p).write_text(json.dumps(o,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist() if isinstance(x,np.ndarray) else str(x)))
def load(p):
 im=cv2.imread(str(p));
 if im is None:raise ValueError('unreadable image')
 h,w=im.shape[:2]; k=min(1,1000/w,700/h);return cv2.resize(im,(round(w*k),round(h*k)),interpolation=cv2.INTER_AREA) if k<1 else im

def foreground(im):
 # Robust near-white uniform-background gate; colour difference catches pale coloured metal.
 h,w=im.shape[:2]; band=max(3,int(min(h,w)*.025));border=np.vstack([im[:band].reshape(-1,3),im[-band:].reshape(-1,3),im[:,:band].reshape(-1,3),im[:,-band:].reshape(-1,3)]).astype(float);bg=np.median(border,axis=0)
 if bg.min()<195 or np.percentile(np.linalg.norm(border-bg,axis=1),90)>19:raise ValueError('unsupported background')
 dist=np.linalg.norm(im.astype(np.float32)-bg,axis=2);mask=(dist>max(15,np.percentile(np.linalg.norm(border-bg,axis=1),95)+8)).astype('uint8');mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));n,l,st,c=cv2.connectedComponentsWithStats(mask);keep=np.where(st[1:,4]>max(20,h*w*.00008))[0]+1;mask=np.isin(l,keep).astype('uint8');ys,xs=np.where(mask)
 if len(xs)<h*w*.003:raise ValueError('foreground too sparse')
 x0,x1,y0,y1=xs.min(),xs.max(),ys.min(),ys.max();return mask,dist,(int(x0),int(y0),int(x1+1),int(y1+1))

def holes(mask,box):
 x0,y0,x1,y1=box;w=x1-x0;h=y1-y0
 # Open/closed ring apertures: do not assume all transparent holes are valid lenses.
 c,hier=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE);out=[]
 if hier is None:return []
 for i,p in enumerate(c):
  if hier[0,i,3]<0:continue
  area=cv2.contourArea(p);x,y,pw,ph=cv2.boundingRect(p)
  if area<.045*w*h or pw<.19*w or pw>.55*w or ph<.40*h:continue
  q=cv2.convexHull(p).reshape(-1,2).astype(float)
  if len(q)<8:continue
  solidity=area/max(1,cv2.contourArea(q.astype('float32')))
  if solidity<.62:continue
  out.append({'poly':q,'solidity':float(solidity),'source':'enclosed_aperture','area':float(area)})
 return out

def pair_candidates(mask,box):
 x0,y0,x1,y1=box;w=x1-x0;h=y1-y0;hs=holes(mask,box);best=None
 for a,b in itertools.combinations(hs,2):
  a,b=sorted([a,b],key=lambda z:center(z['poly'])[0]);p,q=a['poly'],b['poly'];c,d=center(p),center(q);aw,bw=np.ptp(p[:,0]),np.ptp(q[:,0]);ah,bh=np.ptp(p[:,1]),np.ptp(q[:,1]);gap=q[:,0].min()-p[:,0].max();span=q[:,0].max()-p[:,0].min();
  if not (.015*w<gap<.26*w and span>.68*w and abs(c[1]-d[1])<.22*h and min(aw,bw)/max(aw,bw)>.62 and min(ah,bh)/max(ah,bh)>.70):continue
  score=2*(1-abs(aw-bw)/max(aw,bw))+(1-abs(ah-bh)/max(ah,bh))+.8*(a['solidity']+b['solidity'])+span/w-2*abs(c[1]-d[1])/h
  # front typically has unobstructed apertures; folded rear has smaller areas / split holes
  score+=2*(a['area']+b['area'])/(w*h)
  if best is None or score>best['score']:best={'polys':[p,q],'score':float(score),'source':'enclosed_apertures','span_fraction':float(span/w),'aspect':float(min(aw,bw)/max(aw,bw))}
 return best

def observe(p):
 im=load(p);mask,dist,box=foreground(im);x0,y0,x1,y1=box;w=x1-x0;h=y1-y0;pair=pair_candidates(mask,box);return {'path':str(p),'image':im,'mask':mask,'dist':dist,'box':box,'pair':pair,'aspect':w/h}

def side_profile(o):
 # Image-left or image-right front determined by dense tall end. Track visible bands in the remaining span.
 mask=o['mask'];x0,y0,x1,y1=o['box'];m=mask[y0:y1,x0:x1];h,w=m.shape
 if w/h<2.15:raise ValueError('not side-like aspect')
 n=max(3,int(w*.19));left=np.count_nonzero(m[:,:n]);right=np.count_nonzero(m[:,-n:]);flip=right>left;m=m[:,::-1] if flip else m
 # two arm tracks in column runs: reject overlaps, gaps and weak support; no anatomical assignment.
 xx=[];aa=[];bb=[];widths=[]
 for x in range(int(w*.27),int(w*.94)):
  ys=np.flatnonzero(m[:,x]);runs=np.split(ys,np.where(np.diff(ys)>2)[0]+1);runs=[r for r in runs if len(r)>=2 and len(r)<h*.30]
  if len(runs)!=2:continue
  a,b=runs;gap=b[0]-a[-1];
  if gap<max(2,h*.025):continue
  xx.append(x);aa.append(float(a.mean()));bb.append(float(b.mean()));widths.append([float(a[-1]-a[0]+1),float(b[-1]-b[0]+1)])
 coverage=len(xx)/max(1,int(w*.94)-int(w*.27))
 if coverage<.66 or len(xx)<35 or (max(xx)-min(xx))<.53*w:raise ValueError('insufficient two-band side evidence')
 # Extract shape of average projected track, use measured slope and curve only within observed interval.
 t=(np.asarray(xx)-xx[0])/(xx[-1]-xx[0]);u=np.linspace(0,1,33);ys=np.asarray([aa,bb]);
 paths=np.array([np.interp(u,t,a) for a in ys]);paths=np.array([cv2.GaussianBlur(a.reshape(1,-1),(5,1),0).ravel() for a in paths]);
 drop=(paths[:,-1]-paths[:,0])/(xx[-1]-xx[0]);
 if np.any(drop<-.10) or np.any(drop>.65):raise ValueError('side curvature outside safe range')
 return {'coverage':float(coverage),'x':xx,'ys':[aa,bb],'widths':widths,'flipped':bool(flip),'drop_ratio':drop.tolist(),'projected_paths_normalized':((paths-paths[:,:1])/(xx[-1]-xx[0])).tolist(),'observed_x_fraction':[xx[0]/w,xx[-1]/w],'identity_verified':False}

def classify(obs):
 candidates=[o for o in obs if o.get('pair') and o['aspect']>1.9];
 if not candidates:raise ValueError('no reliable transparent front lens pair (opaque/low contrast unsupported)')
 candidates.sort(key=lambda o:o['pair']['score'],reverse=True);front=candidates[0];side=[]
 for o in obs:
  if o is front:continue
  try:
   prof=side_profile(o);side.append((prof['coverage']+.10*min(o['aspect'],5),o,prof))
  except ValueError:pass
 if not side:raise ValueError('no reliable side profile')
 side.sort(key=lambda s:s[0],reverse=True);_,s,p=side[0]
 # remaining observations not geometrically fitted: record hypotheses, reject ambiguous rear/oblique labels.
 return front,s,p,[(o['path'],'frontal_or_rear_candidate' if o.get('pair') else 'unresolved_oblique_or_other') for o in obs if o is not front and o is not s]

def rim_width_from_pixels(front,warped_poly,all_lens_xy,default_wall):
 # Map warped native XY into the selected front image with common lens-span similarity.
 target=np.vstack(front['pair']['polys']);native=all_lens_xy.copy();native[:,1]*=-1;k=np.ptp(target[:,0])/np.ptp(native[:,0]);offset=(target.min(0)+target.max(0))/2-(native.min(0)+native.max(0))*k/2
 p=warped_poly.copy();p[:,1]*=-1;p=p*k+offset;c=p.mean(0);ds=p-c;ds/=np.linalg.norm(ds,axis=1)[:,None];mask=front['mask'];h,w=mask.shape;out=np.full(len(p),np.nan);step=.5;maxdist=min(8*k,front['box'][2]*.10)
 for i,(pt,d) in enumerate(zip(p,ds)):
  t=np.arange(-2,maxdist+step,step);xy=np.rint(pt+t[:,None]*d).astype(int);valid=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h);on=np.zeros(len(t),bool);on[valid]=mask[xy[valid,1],xy[valid,0]]>0;idx=np.flatnonzero(on&(t>=-1.5)&(t<=4))
  if not len(idx):continue
  j=idx[0];stop=None
  for n in range(j+1,len(t)-3):
   if not on[n:n+4].any():stop=n;break
  if stop is None:continue
  width=t[stop]/k
  if .12<width<7.0:out[i]=width
 good=np.isfinite(out);coverage=float(good.mean())
 if coverage<.45:return np.full(len(p),default_wall),coverage
 ii=np.flatnonzero(good);x=np.arange(len(out));out=np.interp(x,np.r_[ii-len(out),ii,ii+len(out)],np.tile(out[good],3));out=np.clip(out,.45,6.5)
 # Circular robust filter; do not extrapolate arbitrary spikes at bridge and temples.
 out=np.median(np.array([np.roll(out,j) for j in range(-3,4)]),axis=0);out=sum(np.roll(out,j)*k for j,k in zip([-2,-1,0,1,2],[.08,.22,.4,.22,.08]));return out,coverage

def native_parts(a,warped,helpers,profile,front=None):
 parts={};mats={};pivots={};details={};all_lens_xy=np.vstack([warped[n][:,:2] for n in ['LeftLens','RightLens']]);
 for side in ['Left','Right']:
  n=side+'Lens';v,f,_=a.mesh[n];q=warped[n];parts[n]=mesh(q,f);poly=q[:128,:2];c=poly.mean(0)
  # Preserve template thickness prior; replace duplicated endpiece shell with single annulus.
  rim=side+'Rim';rv=a.mesh[rim][0];wall=float(np.clip((np.ptp(rv[:,1])-np.ptp(v[:,1]))/2,.7,4.5));z=float(np.ptp(rv[:,2])/2);d=poly-c;length=np.linalg.norm(d,axis=1);inner=c+d*((length-.18)/length)[:,None];widths,coverage=rim_width_from_pixels(front,poly,all_lens_xy,wall) if front is not None else (np.full(len(poly),wall),0.);outer=c+d*((length+widths)/length)[:,None];rings=[np.c_[outer,np.full(128,z)],np.c_[inner,np.full(128,z)],np.c_[inner,np.full(128,-z)],np.c_[outer,np.full(128,-z)]];vv,ff=rings_surface(rings+[rings[0]]);parts[rim]=mesh(vv,ff)
  n=side+'Hinge';v,f,_=a.mesh[n];pv=np.asarray(a.registry()['sides'][side]['pivot']);shift=warped[n].mean(0)-v.mean(0);# align root to new ring edge, keep joint behind lens
  sign=np.sign(pv[0]);edge=outer[np.argmax(sign*outer[:,0])];newpv=pv+shift;newpv[0]=edge[0]-sign*.4;newpv[1]=edge[1];newpv[2]=min(newpv[2],-z-1.1);shift=newpv-pv;pivots[side]=newpv.tolist();parts[n]=hinge_union(mesh(v,f),shift)
  n=side+'Temple';v,f,_=a.mesh[n];orig=v[:40].reshape(4,10,3).astype(float);c0=orig.mean(1);tt=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c0,axis=0),axis=1))];tt/=tt[-1];t=np.unique(np.r_[np.linspace(0,1,49),tt]);rings=PchipInterpolator(tt,orig,axis=0)(t);cent=rings.mean(1);depth=float(c0[0,2]-c0[-1,2]);
  # Shared observed profile only; unknown left/right identity and uncalibrated side projection.
  prof=np.mean(profile['projected_paths_normalized'],axis=0);u=np.linspace(0,1,len(prof));lo,hi=profile['observed_x_fraction'];base=np.interp(t,np.r_[0,lo,u[1:]*(hi-lo)+lo,1],np.r_[0,0,prof[1:],prof[-1]],left=0,right=prof[-1]);dy=-base*depth*(hi-lo);w=np.clip((t-tt[1])/.22,0,1);w=w*w*(3-2*w);rings[:,:,1]+=(w*(c0[0,1]+dy-cent[:,1]))[:,None];rings+=shift;parts[n]=tube(rings);details[side]={'rim_radial_width_mm_assumed_range':[float(widths.min()),float(widths.max())],'rim_ray_support_fraction':coverage,'template_depth_mm_assumed':depth,'shared_projected_profile':True,'stations':len(t),'centerline_arc_mm_assumed':float(np.linalg.norm(np.diff(rings.mean(1),axis=0),axis=1).sum())}
 # bridge: use warped source shape; safety screen will reject collisions, no fake certification.
 v,f,_=a.mesh['Bridge'];base=warped['Bridge'].copy();mid=base[:,0].mean();bridge=None
 for k in np.linspace(1.,.72,15):
  q=base.copy();q[:,0]=mid+(q[:,0]-mid)*k;trial=mesh(q,f)
  if any(cross_screen(trial,parts[s+'Lens'])[0] for s in ['Left','Right']):continue
  if all(cross_screen(trial,parts[s+'Rim'])[0]>0 for s in ['Left','Right']):bridge=trial;break
 if bridge is None:raise ValueError('bridge cannot clear lenses while attaching both rims')
 parts['Bridge']=bridge
 for n in parts:mats[n]=a.mesh[n][2]['material']
 return parts,mats,pivots,details

def patch_export(path,a,parts,pivots,front,side,template_width):
 b=Path(path).read_bytes();magic,ver,total,n,kind=struct.unpack_from('<4sIIII',b);j=json.loads(b[20:20+n]);tail=b[20+n:];anchor=[float(parts['Bridge'].bounds[:,0].mean()*.001),float(parts['Bridge'].bounds[:,1].mean()*.001),float(parts['Bridge'].bounds[0,2]*.001)];j['scenes'][0]['nodes'].append(len(j['nodes']));j['nodes'].append({'name':'LM_BridgeFit','translation':anchor});meta={'schema':'jigu.vto-fit/1','asset_status':'diagnostic_only','production_ready':False,'units':'m','up':'+Y','front':'+Z','named_left':'+X','anatomical_identity_verified':False,'bridge_anchor_node':'LM_BridgeFit','bridge_anchor_m':anchor,'bridge_anchor_evidence':'estimated rear bridge plane','front_width_mm':template_width,'nominal_temple_length_mm':None,'hinge_left_m':(np.array(pivots['Left'])*.001).tolist(),'hinge_right_m':(np.array(pivots['Right'])*.001).tolist(),'hinge_anchor_evidence':'candidate rim attachment','material_policy':'preserve_gltf','source_sha256':sha(a.path),'scale_status':'template-derived not physically measured'}
 # sample frame colour from foreground near upper front; not texture recovery. Avoid altering metal hardware or lens opacity.
 im=front['image'];mask=front['mask'];x0,y0,x1,y1=front['box'];roi=im[y0:y0+int((y1-y0)*.30),x0:x1];mm=mask[y0:y0+int((y1-y0)*.30),x0:x1]>0;pix=roi[mm];
 if len(pix)>20:
  rgb=np.median(pix[:,::-1],axis=0)/255;lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);material_ids={j['meshes'][node['mesh']]['primitives'][0]['material'] for node in j['nodes'] if 'mesh' in node and node['name'].endswith('Rim')}
  for i in material_ids:
   p=j['materials'][i]['pbrMetallicRoughness'];p['baseColorFactor']=[*lin.tolist(),1.];
 j['asset']['generator']='Jigu V8 experimental';j['extras']={'status':'diagnostic_only','production_ready':False,'units':'metres','source_sha256':sha(a.path),'photo_guided_front_and_shared_side':True,'physical_ground_truth':False,'jigu_vto_fit':meta,'material_evidence':'median upper-front foreground colour; no recovered texture','unverified_scale':True};r=json.dumps(j,separators=(',',':')).encode();r+=b' '*((-len(r))%4);Path(path).write_bytes(struct.pack('<4sIIII',b'glTF',2,20+len(r)+len(tail),len(r),0x4e4f534a)+r+tail);meta['glb_sha256']=sha(path);meta['model_url']=Path(path).name;write(Path(path).with_suffix('.fit.json'),meta)
 return meta

def reconstruct(paths,templates,out,refine_rims=True,max_templates=3):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);report={'production_ready':False,'input_count':len(paths),'inputs':[{'name':Path(p).name,'sha256':sha(p)} for p in paths],'status':'rejected','stage':'observations'};obs=[]
 for p in paths:
  try:obs.append(observe(p))
  except ValueError as e:report.setdefault('rejected_views',[]).append({'name':Path(p).name,'reason':str(e)})
 try:
  if len(obs)<3:raise ValueError('fewer than three usable views')
  front,s,profile,other=classify(obs);report.update(front=Path(front['path']).name,side=Path(s['path']).name,other_view_hypotheses=other,side_profile={k:v for k,v in profile.items() if k not in ['x','ys','widths']},stage='template_ranking')
  # Save pixel overlays for human review, no labels used.
  im=front['image'].copy();
  for p in front['pair']['polys']:cv2.polylines(im,[p.astype('int32')],True,(0,180,0),2)
  cv2.imwrite(str(out/'front_overlay.jpg'),im);im=s['image'].copy();x0,y0,x1,y1=s['box'];xx=np.array(profile['x']);xx=x1-1-xx if profile['flipped'] else x0+xx
  for yy in profile['ys']:cv2.polylines(im,[np.c_[xx,np.array(yy)+y0].astype('int32')],False,(0,180,0),2)
  cv2.imwrite(str(out/'side_overlay.jpg'),im)
  pol=np.array([resample(p,128,True) for p in front['pair']['polys']]);rank=[]
  for a in templates:
   try:rank.append((ranking(a,pol),a))
   except Exception:continue
  rank.sort(key=lambda x:x[0]);report['ranked_templates']=[{'template':a.path.stem,'score':score} for score,a in rank];report['stage']='mesh_gate';attempts=[];report['attempts']=attempts
  for score,a in rank[:max_templates]:
   attempt={'template':a.path.stem,'score':score};attempts.append(attempt)
   try:
    if score>.13:raise ValueError('poor shape prior')
    warp=Warp(a,pol);q,h=warp.apply();local=checks(a,q);attempt['warp_checks']=local
    if not local['pass_local_checks']:raise ValueError('unsafe contour warp')
    before=ious(a,{n:v for n,(v,f,p) in a.mesh.items()},warp.target);after=ious(a,q,warp.target);attempt.update(fitting_iou_before=before,fitting_iou_after=after)
    if min(after)<.92:raise ValueError('low contour fit')
    parts,mats,pivots,details=native_parts(a,q,h,profile,front if refine_rims else None);screen=validate(parts);attempt['mesh_screen']={k:v for k,v in screen.items() if k!='cross_component_pairs'};attempt['unexpected_pairs']=[p for p in screen['cross_component_pairs'] if not p['expected_attachment_pair'] and p['surface_contact_or_intersection_pairs']];attempt['expected_contact_pairs']=sum(p['surface_contact_or_intersection_pairs'] for p in screen['cross_component_pairs'] if p['expected_attachment_pair']);contacts={frozenset(p['parts']):p['surface_contact_or_intersection_pairs'] for p in screen['cross_component_pairs']};attempt['missing_attachments']=[list(pair) for side in ['Left','Right'] for pair in [(side+'Rim','Bridge'),(side+'Rim',side+'Hinge'),(side+'Hinge',side+'Temple'),(side+'Rim',side+'Lens')] if not contacts.get(frozenset(pair),0)];
    if attempt['missing_attachments'] or screen['intra_component_flags'] or screen['unexpected_cross_component_flags'] or any(not p['watertight'] or not p['winding_consistent'] or p['connected_shells']!=1 or p['zero_area_triangles'] for p in screen['parts'].values()):raise ValueError('mesh topology/contact gate failed')
    width=float(np.ptp(np.vstack([parts[n].vertices for n in ['LeftRim','RightRim','Bridge']])[:,0]));path=out/'diagnostic.glb';export(a,parts,mats,pivots,path);meta=patch_export(path,a,parts,pivots,front,s,width);scene=trimesh.load(path,force='scene');assert len(scene.geometry)==9 and all(np.isfinite(m.vertices).all() for m in scene.geometry.values());report.update(status='diagnostic_export',stage='complete',selected_template=a.path.stem,front_width_mm_assumed=width,temple_details=details,fit_metadata=meta,vertices=sum(len(m.vertices) for m in scene.geometry.values()),triangles=sum(len(m.faces) for m in scene.geometry.values()));break
   except (ValueError,AssertionError,KeyError,RuntimeError) as e:attempt['rejection']=str(e) or 'assertion failed'
  if report['status']!='diagnostic_export':report['reason']='all attempted candidates failed geometry gates'
 except ValueError as e:report['reason']=str(e)
 write(out/'report.json',report);return report

if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('images',nargs='+');ap.add_argument('--templates',default='templates');ap.add_argument('--output',required=True);args=ap.parse_args();r=reconstruct(args.images,[Asset(p) for p in sorted(Path(args.templates).glob('*.glb'))],args.output);print(r['status'],r.get('reason',''))
