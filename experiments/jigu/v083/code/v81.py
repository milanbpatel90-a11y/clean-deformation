"""Experimental image-driven component fusion. V8 topology gates retained."""
from pathlib import Path
import cv2,numpy as np, json,struct,copy,math
import v8 as base
from v8 import *
from scipy.ndimage import median_filter
ORIGINAL_OBSERVE=base.observe;ORIGINAL_SIDE=base.side_profile;ORIGINAL_RANK=base.ranking;ORIGINAL_NATIVE=base.native_parts;ORIGINAL_PATCH=base.patch_export
AI=None;CURRENT=None

def opaque_pair(o):
 # Recover large filled lens lobes by separation at narrow bridge, no SKU coordinates.
 m=o['mask'];x0,y0,x1,y1=o['box'];w=x1-x0;h=y1-y0
 if not 1.9<w/h<4.8:return None
 crop=m[y0:y1,x0:x1];density=crop.sum(0);mid=int(.4*w)+int(np.argmin(density[int(.4*w):int(.6*w)]));
 if density[mid]>h*.48:return None
 polys=[];areas=[];widths=[];heights=[];tints=[];rimcolors=[];thickness=[];lens_masks=[]
 # Open the thin bridge/endpiece connections globally rather than cutting a lens at the midpoint.
 candidates=None
 for fraction in [.18,.22,.26,.30]:
  k=max(3,int(h*fraction)|1);cl=cv2.morphologyEx(crop,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)));cs,_=cv2.findContours(cl,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cs=sorted(cs,key=cv2.contourArea,reverse=True)
  if len(cs)>=2 and cv2.contourArea(cs[1])>.15*w*h:
   candidates=sorted(cs[:2],key=lambda p:cv2.boundingRect(p)[0]);break
 if candidates is None:return None
 for p in candidates:
  a=0;area=cv2.contourArea(p);x,y,pw,ph=cv2.boundingRect(p)
  if area<.15*w*h or pw<.25*w or ph<.65*h:return None
  p=p.reshape(-1,2)+[x0+a,y0];q=cv2.convexHull(p.astype('float32')).reshape(-1,2);c=center(q);r=radial(q,c);ds=np.c_[np.cos(THETA),np.sin(THETA)];# boundary gradient inside outer contour, conservative rim estimate
  gray=cv2.cvtColor(o['image'],cv2.COLOR_BGR2GRAY).astype(float);maxoff=max(2,min(22,int(h*.15)));off=[]
  for rr,d in zip(r,ds):
   ts=np.arange(1,maxoff+1);xy=np.rint(c+(rr-ts)[:,None]*d).astype(int);xy[:,0]=np.clip(xy[:,0],0,gray.shape[1]-1);xy[:,1]=np.clip(xy[:,1],0,gray.shape[0]-1);v=gray[xy[:,1],xy[:,0]];grad=np.abs(np.diff(v));idx=int(np.argmax(grad));off.append(idx+2 if grad[idx]>12 and idx<maxoff-2 else max(1.5,h*.018))
  off=median_filter(off,size=9,mode='wrap');off=np.clip(off,1.5,h*.14);inner=c+(r-off)[:,None]*ds;inner=cv2.convexHull(inner.astype('float32')).reshape(-1,2).astype(float)
  # In dark opaque acetate, a grayscale transition is more informative than a fixed thin inset.
  outer_mask=np.zeros(m.shape,np.uint8);cv2.fillPoly(outer_mask,[q.astype('int32')],1);values=gray[outer_mask>0]
  if np.median(values)<135 and np.mean(values<45)>.07:
   contrast=((gray>45)&(gray<225)&(m>0)&(outer_mask>0)).astype('uint8');kk=max(3,int(h*.035)|1);contrast=cv2.morphologyEx(contrast,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(kk,kk)));cc,_=cv2.findContours(contrast,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
   if cc:
    best=max(cc,key=cv2.contourArea);candidate=cv2.convexHull(best).reshape(-1,2).astype(float)
    if .60<cv2.contourArea(best)/max(1,area)<.96 and np.ptp(candidate[:,0])>.75*pw and np.ptp(candidate[:,1])>.75*ph:
     inner=candidate;off=np.maximum(off, np.median(r)-np.median(radial(candidate,center(candidate))))
  lm=np.zeros(m.shape,np.uint8);cv2.fillPoly(lm,[np.rint(inner).astype('int32')],1);inside=o['image'][lm>0];
  if len(inside)<100 or np.mean(m[lm>0])<.75:return None
  polys.append(inner);areas.append(area);widths.append(pw);heights.append(ph);thickness.append(float(np.median(off)));lens_masks.append(lm)
  tints.append(np.median(inside[:,::-1],axis=0).tolist())
 if min(widths)/max(widths)<.72 or min(heights)/max(heights)<.8:return None
 span=polys[1][:,0].max()-polys[0][:,0].min();gap=polys[1][:,0].min()-polys[0][:,0].max()
 if span<.70*w or not .006*w<gap<.26*w:return None
 lens_mask=np.maximum(*lens_masks);overlap=float(np.sum((o.get('ai_mask',np.zeros_like(m))>0)&(lens_mask>0))/max(1,lens_mask.sum()));score=5.5+2*sum(areas)/(w*h)-3*overlap-2*abs(widths[0]-widths[1])/w
 return {'polys':polys,'score':float(score),'source':'opaque_lobe_gradient_inset','span_fraction':float(span/w),'aspect':float(min(widths)/max(widths)),'rim_inset_px':thickness,'lens_rgb':tints,'ai_temple_lens_overlap':overlap}

def observe81(p):
 o=ORIGINAL_OBSERVE(p);o['ai_mask']=AI.get(p,o['image']) if AI is not None else np.zeros_like(o['mask']);o['ai_pixels']=int(o['ai_mask'].sum());o['ai_fg_overlap']=float(np.sum((o['ai_mask']>0)&(o['mask']>0))/max(1,o['ai_pixels']));
 if o['pair'] is None:o['pair']=opaque_pair(o)
 # favor transparent evidence; opaque fallback should not steal a valid front view.
 if o['pair'] and o['pair']['source']=='opaque_lobe_gradient_inset':o['pair']['score']-=1.3
 return o

def side81(o):
 try:
  p=ORIGINAL_SIDE(o);p['method']='V8_two_band';p['ai_support_fraction']=float(np.sum((o['ai_mask']>0)&(o['mask']>0))/max(1,o['ai_mask'].sum()));return p
 except ValueError:pass
 # AI-assisted evidence on isolated shafts; only foreground-supported masks; single track is explicitly mirrored.
 x0,y0,x1,y1=o['box'];m=o['mask'][y0:y1,x0:x1];ai=o['ai_mask'][y0:y1,x0:x1];h,w=m.shape
 if w/h<1.95:raise ValueError('not side-like')
 n=max(3,int(w*.19));flip=np.count_nonzero(m[:,-n:])>np.count_nonzero(m[:,:n]);m=m[:,::-1] if flip else m;ai=ai[:,::-1] if flip else ai
 fused=(m>0)&(cv2.dilate(ai,np.ones((3,3),np.uint8))>0);xs=[];aa=[];bb=[];wid=[];two=0
 for x in range(int(w*.24),int(w*.96)):
  ys=np.flatnonzero(fused[:,x]);runs=np.split(ys,np.where(np.diff(ys)>3)[0]+1);runs=[r for r in runs if 2<=len(r)<h*.34]
  if not runs:continue
  if len(runs)>2:runs=sorted(sorted(runs,key=len,reverse=True)[:2],key=lambda r:r[0])
  a,b=runs[0],runs[-1];two+=len(runs)==2;xs.append(x);aa.append(float(a.mean()));bb.append(float(b.mean()));wid.append([float(len(a)),float(len(b))])
 if len(xs)<35 or (max(xs)-min(xs))<.50*w or len(xs)/(.72*w)<.55:raise ValueError('insufficient AI-supported side evidence')
 # one or two visible tracks: mean centerline, no independent identity. robust filter suppresses switching spikes
 t=(np.array(xs)-xs[0])/(xs[-1]-xs[0]);u=np.linspace(0,1,33);ys=np.array([aa,bb]);paths=np.array([np.interp(u,t,median_filter(a,size=7)) for a in ys]);paths=np.array([cv2.GaussianBlur(a.reshape(1,-1),(5,1),0).ravel() for a in paths]);drop=(paths[:,-1]-paths[:,0])/(xs[-1]-xs[0]);
 if np.any(drop<-.12) or np.any(drop>.65):raise ValueError('AI side curvature outside safe range')
 return {'coverage':len(xs)/(.72*w),'x':xs,'ys':[aa,bb],'widths':wid,'flipped':bool(flip),'drop_ratio':drop.tolist(),'projected_paths_normalized':((paths-paths[:,:1])/(xs[-1]-xs[0])).tolist(),'observed_x_fraction':[xs[0]/w,xs[-1]/w],'identity_verified':False,'method':'V63_foreground_supported_fallback','two_band_fraction':two/len(xs),'ai_support_fraction':float(fused.sum()/max(1,ai.sum()))}

def classify81(obs):
 global CURRENT
 candidates=[o for o in obs if o.get('pair') and o['aspect']>1.9]
 if not candidates:raise ValueError('no reliable front lens pair')
 front=max(candidates,key=lambda o:o['pair']['score']);side=[]
 for o in obs:
  if o is front or o.get('pair'):continue
  try:
   p=side81(o);score=p['coverage']+.10*min(o['aspect'],5)+(.65 if p['method']=='V8_two_band' else .40*p.get('two_band_fraction',0));side.append((score,o,p))
  except ValueError:pass
 if not side:raise ValueError('no reliable side profile')
 _,s,p=max(side,key=lambda t:t[0]);CURRENT=front;return front,s,p,[(o['path'],'unresolved') for o in obs if o is not front and o is not s]

base_classify=base.classify

def rank81(a,pol):
 shape=ORIGINAL_RANK(a,pol);front=CURRENT
 if front is None:return shape
 # normalized observed vs template rim thickness; material is a visual construction prior, not chemistry.
 im=front['mask'];target=np.vstack(front['pair']['polys']);span=np.ptp(target[:,0]);rat=[]
 if front['pair']['source']=='opaque_lobe_gradient_inset':rat=front['pair']['rim_inset_px'];observed=float(np.median(rat)/span)
 else:
  for p in front['pair']['polys']:
   c=center(p);r=radial(p,c);ds=np.c_[np.cos(THETA),np.sin(THETA)];
   for rr,d in zip(r,ds):
    ts=np.arange(0,max(3,min(30,int(span*.07))));xy=np.rint(c+(rr+ts)[:,None]*d).astype(int);xy[:,0]=np.clip(xy[:,0],0,im.shape[1]-1);xy[:,1]=np.clip(xy[:,1],0,im.shape[0]-1);z=im[xy[:,1],xy[:,0]];hit=np.flatnonzero(z)
    if len(hit) and hit[0]<4:
     stop=np.flatnonzero(z[hit[0]:]==0)
     if len(stop) and 1<=stop[0]<len(ts)-1:rat.append(float(stop[0]))
  observed=float(np.median(rat)/span) if len(rat)>30 else None
 if observed is None:return shape
 prior=np.mean([(np.ptp(a.mesh[s+'Rim'][0][:,1])-np.ptp(a.mesh[s+'Lens'][0][:,1]))/2 for s in ['Left','Right']])/a.registry()['lens_span'];pen=min(.028,.012*abs(np.log(max(observed,.002)/max(prior,.002))));return shape+pen

ORIGINAL_RIM=base.rim_width_from_pixels

def endpiece_rim(front,poly,all_xy,default):
 # Preserve baseline rays and extend only the outboard sector with continuous foreground support.
 widths,coverage=ORIGINAL_RIM(front,poly,all_xy,default);target=np.vstack(front['pair']['polys']);native=all_xy.copy();native[:,1]*=-1;k=np.ptp(target[:,0])/np.ptp(native[:,0]);offset=(target.min(0)+target.max(0))/2-(native.min(0)+native.max(0))*k/2
 p=poly.copy();p[:,1]*=-1;p=p*k+offset;c=p.mean(0);d=p-c;d/=np.linalg.norm(d,axis=1)[:,None];sign=np.sign(c[0]-(target[:,0].min()+target[:,0].max())/2);mask=front['mask'];h,w=mask.shape;extra=widths.copy();valid=np.zeros(len(p),bool)
 for i,(q,v) in enumerate(zip(p,d)):
  if sign*v[0]<.72:continue
  t=np.arange(-1.5,10.5*k,.5);xy=np.rint(q+t[:,None]*v).astype(int);ok=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h);on=np.zeros(len(t),bool);on[ok]=mask[xy[ok,1],xy[ok,0]]>0;idx=np.flatnonzero(on&(t<=3))
  if not len(idx):continue
  j=idx[0];stop=next((n for n in range(j+1,len(t)-3) if not on[n:n+4].any()),None)
  if stop is None:continue
  z=t[stop]/k
  if widths[i]+.3<z<10 and np.mean(on[j:stop])>.90:extra[i]=z;valid[i]=True
 # isolated rays do not establish endpieces. Require contiguous support, blend for smooth single shell.
 support=np.sum([np.roll(valid,j) for j in range(-2,3)],axis=0)>=3;extra=np.where(support,extra,widths);extra=np.maximum(widths,sum(np.roll(extra,j)*a for j,a in zip([-2,-1,0,1,2],[.08,.22,.4,.22,.08])));return extra,coverage

def proxy_parts(parts,front):
 pol=front['pair']['polys'];target=np.vstack(pol);ls=np.vstack([parts[k].vertices[:,:2] for k in ['LeftLens','RightLens']]);ls[:,1]*=-1;k=np.ptp(target[:,0])/np.ptp(ls[:,0]);off=(target.min(0)+target.max(0))/2-(ls.min(0)+ls.max(0))*k/2;pred=np.zeros(front['mask'].shape,np.uint8);lens=pred.copy()
 for name,g in parts.items():
  if name.endswith('Temple'):continue
  xy=g.vertices[:,:2].copy();xy[:,1]*=-1;pts=np.rint(xy*k+off).astype('int32');canvas=lens if name.endswith('Lens') else pred
  for face in g.faces:cv2.fillConvexPoly(canvas,pts[face],1)
 valid=lens==0;a=(pred>0)&valid;b=(front['mask']>0)&valid;return float((a&b).sum()/max(1,(a|b).sum()))

def safe_parts(parts):
 screen=validate(parts);contacts={frozenset(p['parts']):p['surface_contact_or_intersection_pairs'] for p in screen['cross_component_pairs']};required=[pair for s in ['Left','Right'] for pair in [(s+'Rim','Bridge'),(s+'Rim',s+'Hinge'),(s+'Hinge',s+'Temple'),(s+'Rim',s+'Lens')]];return not(screen['intra_component_flags'] or screen['unexpected_cross_component_flags'] or any(not contacts.get(frozenset(pair),0) for pair in required) or any(not p['watertight'] or not p['winding_consistent'] or p['connected_shells']!=1 or p['zero_area_triangles'] for p in screen['parts'].values()))

def native81(a,q,h,profile,front=None):
 orig=None;err=None
 try:orig=ORIGINAL_NATIVE(a,q,h,profile,front)
 except ValueError as e:err=e
 if front is None:
  if orig is None:raise err
  return orig
 before=proxy_parts(orig[0],front) if orig else None;trial=None;reason='no improvement';after=None
 try:
  base.rim_width_from_pixels=endpiece_rim;trial=ORIGINAL_NATIVE(a,q,h,profile,front);after=proxy_parts(trial[0],front)
  if before is not None and after<before+.002:reason='proxy improvement below 0.002';trial=None
  elif not safe_parts(trial[0]):reason='extension failed topology/contact screen';trial=None
  else:reason='selected'
 except ValueError as e:reason=str(e);trial=None
 finally:base.rim_width_from_pixels=ORIGINAL_RIM
 if trial is None and orig is None:raise err or ValueError(reason)
 chosen=trial if trial is not None else orig
 for item in chosen[3].values():item.update({'endpiece_extension_selected':trial is not None,'baseline_outer_proxy':before,'candidate_outer_proxy':after,'endpiece_decision':reason})
 return chosen

def patch81(path,a,parts,pivots,front,side,width):
 meta=ORIGINAL_PATCH(path,a,parts,pivots,front,side,width);b=Path(path).read_bytes();n=struct.unpack_from('<I',b,12)[0];j=json.loads(b[20:20+n]);tail=b[20+n:];oldm=copy.deepcopy(j['materials']);evidence={};
 # Sample rim/temple separately, maintain lens alpha for clear frames. Tint is an appearance estimate, not transmission.
 def lin(rgb):
  x=np.array(rgb,dtype=float)/255;return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4).tolist()
 nodes={node['name']:node for node in j['nodes'] if 'mesh' in node};sm=side['mask'];x0,y0,x1,y1=side['box'];roi=np.zeros_like(sm);roi[y0:y1,x0+int((x1-x0)*.30):x0+int((x1-x0)*.91)]=1;support=(sm>0)&(side['ai_mask']>0)&(roi>0);pix=side['image'][support];
 if len(pix)>40:evidence['temple_rgb']=np.median(pix[:,::-1],axis=0).tolist()
 for name,node in nodes.items():
  prim=j['meshes'][node['mesh']]['primitives'][0];orig=copy.deepcopy(oldm[prim['material']]);p=orig['pbrMetallicRoughness'];changed=False
  if name.endswith('Temple') and 'temple_rgb' in evidence:p['baseColorFactor']=[*lin(evidence['temple_rgb']),1.];changed=True
  if name.endswith('Lens') and front['pair']['source']=='opaque_lobe_gradient_inset':
   rgb=front['pair']['lens_rgb'][0 if name=='RightLens' else 1];p['baseColorFactor']=[*lin(rgb),.65];orig['alphaMode']='BLEND';p['metallicFactor']=0.;p['roughnessFactor']=.12;changed=True;evidence['lens_alpha_assumed']=.65;evidence['lens_rgb']=front['pair']['lens_rgb']
  if changed:orig['name']=name+'_photo_estimate';prim['material']=len(j['materials']);j['materials'].append(orig)
 j['asset']['generator']='Jigu V8.1 experimental';j['extras']['material_evidence_v81']=evidence;j['extras']['lens_source']=front['pair']['source'];j['extras']['physical_ground_truth']=False
 r=json.dumps(j,separators=(',',':')).encode();r+=b' '*((-len(r))%4);Path(path).write_bytes(struct.pack('<4sIIII',b'glTF',2,20+len(r)+len(tail),len(r),0x4e4f534a)+r+tail);meta['glb_sha256']=sha(path);meta['material_evidence_v81']=evidence;write(Path(path).with_suffix('.fit.json'),meta);return meta

def reconstruct81(paths,templates,out,ai):
 global AI,CURRENT
 AI=ai;CURRENT=None;base.observe=observe81;base.side_profile=side81;base.classify=classify81;base.ranking=rank81;base.patch_export=patch81;base.native_parts=native81
 try:
  r=base.reconstruct(paths,templates,out,max_templates=len(templates));r['lens_source']=CURRENT['pair']['source'] if CURRENT else None;r['checkpoint_sha256']=sha(ai.root/'model63/best.pt');r['AI_task']='V6.3 binary temple only';write(Path(out)/'report.json',r);return r
 finally:base.observe=ORIGINAL_OBSERVE;base.side_profile=ORIGINAL_SIDE;base.classify=base_classify;base.ranking=ORIGINAL_RANK;base.patch_export=ORIGINAL_PATCH;base.native_parts=ORIGINAL_NATIVE
