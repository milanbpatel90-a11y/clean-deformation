"""V8.2 experimental hybrid component evidence, two-track hypotheses, and projected textures."""
from v81 import *
import v81 as old
from scipy.ndimage import distance_transform_edt
from PIL import Image
import io
GUIDE=None;EVIDENCE=[];FLAGS={}
def lens_mask(o):
 m=np.zeros_like(o['mask']);
 for p in o['pair']['polys']:cv2.fillPoly(m,[p.astype('int32')],1)
 return m

def rear_features(o):
 l=lens_mask(o);x0,y0,x1,y1=o['box'];w=x1-x0;h=y1-y0;gray=cv2.cvtColor(o['image'],cv2.COLOR_BGR2GRAY);k=max(3,int(h*.10)|1);bh=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)));er=cv2.erode(l,np.ones((9,9),np.uint8));z=((bh>10)&(er>0)).astype('uint8');hor=cv2.morphologyEx(z,cv2.MORPH_OPEN,np.ones((1,max(3,int(w*.10))),np.uint8));over=float((o['ai_mask']*l).sum()/max(1,l.sum()));horizontal=float(hor.sum()/max(1,l.sum()));return {'lens_temple_overlap':over,'horizontal_dark_fraction':horizontal,'score':float(o['pair']['score']-3*over-4*horizontal)}
def classify82(obs):
 global EVIDENCE
 cs=[o for o in obs if o.get('pair') and o['aspect']>1.9];EVIDENCE=[]
 if not cs:raise ValueError('no lens pair')
 opaque=len(cs)>=2 and all(o['pair']['source']=='opaque_lobe_gradient_inset' for o in cs)
 for o in cs:EVIDENCE.append({'name':Path(o['path']).name,**(rear_features(o) if opaque else {'score':float(o['pair']['score'])})})
 ordered=sorted(zip(cs,EVIDENCE),key=lambda z:z[1]['score'],reverse=True);margin=ordered[0][1]['score']-ordered[1][1]['score'] if len(ordered)>1 else None
 if GUIDE:
  front=next((o for o in cs if Path(o['path']).name==GUIDE),None)
  if front is None:raise ValueError('declared front has no reliable pair')
 else:
  if opaque and margin is not None and margin<.12:raise ValueError('opaque front/rear ambiguity; request front confirmation')
  front=ordered[0][0]
 sides=[]
 for o in obs:
  if o is front or o.get('pair'):continue
  try:
   p=old.side81(o);score=p['coverage']+.10*min(o['aspect'],5)+(.65 if p['method']=='V8_two_band' else .4*p.get('two_band_fraction',0));sides.append((score,o,p))
  except ValueError:pass
 if not sides:raise ValueError('no reliable side profile')
 _,s,p=max(sides,key=lambda t:t[0]);old.CURRENT=front;FLAGS.update(view_margin=margin,front_source='declared_front' if GUIDE else 'automatic',side_flipped=p['flipped']);return front,s,p,[(o['path'],'unresolved') for o in obs if o is not front and o is not s]

def projection(parts,front):
 target=np.vstack(front['pair']['polys']);ls=np.vstack([parts[k].vertices[:,:2] for k in ['LeftLens','RightLens']]);ls[:,1]*=-1;k=np.ptp(target[:,0])/np.ptp(ls[:,0]);off=(target.min(0)+target.max(0))/2-(ls.min(0)+ls.max(0))*k/2;return k,off

def bridge_trial(parts,front):
 b=parts['Bridge'];k,off=projection(parts,front);m=front['mask'];lo,hi=b.bounds;xs=np.linspace(lo[0],hi[0],25);rr=[];hits=0
 for i,x in enumerate(xs):
  px=int(round(x*k+off[0]));ybase=(lo[1]+hi[1])/2;half=(hi[1]-lo[1])/2;zbase=(lo[2]+hi[2])/2;zh=(hi[2]-lo[2])/2
  if 0<=px<m.shape[1]:
   yy=np.flatnonzero(m[:,px]);runs=np.split(yy,np.where(np.diff(yy)>1)[0]+1);runs=[r for r in runs if len(r)>=2 and len(r)<.24*(front['box'][3]-front['box'][1])];pred=-ybase*k+off[1]
   if runs:
    r=min(runs,key=lambda r:abs(r.mean()-pred));dist=abs(r.mean()-pred)/k
    if dist<max(3,half*2):
     w=np.sin(np.pi*i/(len(xs)-1))**.6;ybase+=w*np.clip((off[1]-r.mean())/k-ybase,-4,4);half=(1-w)*half+w*np.clip(len(r)/(2*k),.4,4.0);hits+=1
  theta=np.arange(12)*2*np.pi/12;rr.append(np.c_[np.full(12,x),ybase+half*np.cos(theta),zbase+zh*np.sin(theta)])
 if hits<15:raise ValueError('insufficient bridge pixels')
 return tube(np.array(rr)),hits/len(xs)

def temple_trial(a,pivots,profile,side,index):
 n=side+'Temple';orig=a.mesh[n][0][:40].reshape(4,10,3).astype(float);c0=orig.mean(1);tt=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c0,axis=0),axis=1))];tt/=tt[-1];t=np.unique(np.r_[np.linspace(0,1,49),tt]);rings=PchipInterpolator(tt,orig,axis=0)(t);cent=rings.mean(1);depth=float(c0[0,2]-c0[-1,2]);lo,hi=profile['observed_x_fraction'];prof=np.asarray(profile['projected_paths_normalized'][index]);u=np.linspace(0,1,len(prof));curve=np.interp(t,np.r_[0,lo,u[1:]*(hi-lo)+lo,1],np.r_[0,0,prof[1:],prof[-1]]);dy=-curve*depth*(hi-lo);w=np.clip((t-tt[1])/.22,0,1);w=w*w*(3-2*w);rings[:,:,1]+=(w*(c0[0,1]+dy-cent[:,1]))[:,None]
 widths=np.array(profile['widths'])[:,index];xx=np.asarray(profile['x']);frac=lo+(xx-xx[0])/max(1,xx[-1]-xx[0])*(hi-lo);target=np.interp(t,frac,median_filter(widths,size=9))/max(1,xx[-1]-xx[0])*depth*(hi-lo);cy=rings.mean(1)[:,1];oldh=np.ptp(rings[:,:,1],axis=1);ratio=np.clip(target/np.maximum(oldh,.1),.60,1.65);rings[:,:,1]=cy[:,None]+(rings[:,:,1]-cy[:,None])*(1+w*(ratio-1))[:,None];rings+=np.asarray(pivots[side])-np.asarray(a.registry()['sides'][side]['pivot']);return tube(rings),{'track_index':index,'assignment':'hypothesis only, not verified anatomical identity','vertical_thickness_mm_assumed_range':[float(np.ptp(rings[:,:,1],axis=1).min()),float(np.ptp(rings[:,:,1],axis=1).max())],'centerline_arc_mm_assumed':float(np.linalg.norm(np.diff(rings.mean(1),axis=0),axis=1).sum())}

def native82(a,q,h,profile,front=None):
 parts,mats,pivots,details=old.native81(a,q,h,profile,front);before=old.proxy_parts(parts,front);record={'bridge_before_proxy':before,'bridge_selected':False,'temple_two_track_selected':False,'identity_verified':False}
 try:
  trial,cov=bridge_trial(parts,front);candidate=dict(parts,Bridge=trial);after=old.proxy_parts(candidate,front);record.update(bridge_candidate_proxy=after,bridge_pixel_support=cov)
  if after>before+.001 and old.safe_parts(candidate):parts=candidate;record['bridge_selected']=True
 except (ValueError,AssertionError) as e:record['bridge_reason']=str(e)
 try:
  if profile.get('two_band_fraction',1)<.75:raise ValueError('insufficient distinct bands')
  p=np.asarray(profile['projected_paths_normalized']);
  if np.max(abs(p[0]-p[1]))<.015:raise ValueError('tracks too similar')
  cand=dict(parts);dd={}
  for s,i in [('Left',0),('Right',1)]:cand[s+'Temple'],dd[s]=temple_trial(a,pivots,profile,s,i)
  if old.safe_parts(cand):
   parts=cand;record['temple_two_track_selected']=True
   for s in dd:details[s].update(dd[s],shared_projected_profile=False)
  else:record['temple_reason']='two-track mesh gate failed'
 except (ValueError,AssertionError) as e:record['temple_reason']=str(e)
 for d in details.values():d['v82_structure']=record
 return parts,mats,pivots,details

def component_masks(front,side,parts,out):
 k,off=projection(parts,front);m=front['mask'];label=np.zeros(m.shape,np.uint8);label[m>0]=255;names=['RightLens','LeftLens','RightRim','LeftRim','Bridge','RightHinge','LeftHinge'];proposals={}
 for i,n in enumerate(names,1):
  v=parts[n].vertices.copy();v[:,1]*=-1;xy=np.rint(v[:,:2]*k+off).astype('int32');mask=np.zeros_like(m)
  for f in parts[n].faces:cv2.fillConvexPoly(mask,xy[f],1)
  if not n.endswith('Lens'):mask&=m
  proposals[n]=mask;label[mask>0]=i
 for i,n in enumerate(names[:2],1):label[proposals[n]>0]=i
 cv2.imwrite(str(out/'front_component_labels.png'),label);cv2.imwrite(str(out/'side_AI_temple.png'),side['ai_mask']*255);write(out/'component_legend.json',{'labels':{'0':'background','255':'unknown',**{str(i):n for i,n in enumerate(names,1)}},'method':'geometry projected component proposals intersected with foreground; not trained multiclass masks','side_AI':'binary temple only','counts':{n:int((label==i).sum()) for i,n in enumerate(names,1)}});return proposals

def textures(path,parts,front,side,meta,out):
 b=Path(path).read_bytes();n=struct.unpack_from('<I',b,12)[0];j=json.loads(b[20:20+n]);buf=bytearray(b[28+n:]);k,off=projection(parts,front);proposals=component_masks(front,side,parts,out);j.setdefault('images',[]);j.setdefault('textures',[]);j.setdefault('samplers',[{'magFilter':9729,'minFilter':9729,'wrapS':33071,'wrapT':33071}]);records={}
 def append(data,target=None):
  buf.extend(b'\0'*((-len(buf))%4));o=len(buf);buf.extend(data);bv={'buffer':0,'byteOffset':o,'byteLength':len(data)}
  if target:bv['target']=target
  j['bufferViews'].append(bv);return len(j['bufferViews'])-1
 def install(name,im,uv,alpha=1):
  node=next(n for n in j['nodes'] if n['name']==name);p=j['meshes'][node['mesh']]['primitives'][0];uv=np.asarray(uv,dtype='<f4');assert len(uv)==j['accessors'][p['attributes']['POSITION']]['count'];bv=append(uv.tobytes(),34962);j['accessors'].append({'bufferView':bv,'componentType':5126,'count':len(uv),'type':'VEC2'});p['attributes']['TEXCOORD_0']=len(j['accessors'])-1
  f=io.BytesIO();Image.fromarray(im.astype('uint8')).save(f,format='PNG');bv=append(f.getvalue());j['images'].append({'bufferView':bv,'mimeType':'image/png','name':name+'_photo'});j['textures'].append({'source':len(j['images'])-1,'sampler':0});material=copy.deepcopy(j['materials'][p['material']]);material['name']=name+'_V82_photo';mat=material['pbrMetallicRoughness'];mat['baseColorTexture']={'index':len(j['textures'])-1};mat['baseColorFactor']=[1.,1.,1.,alpha];p['material']=len(j['materials']);j['materials'].append(material);records[name]={'size':list(im.shape[:2][::-1]),'alpha_assumed':alpha,'source':'photo projection; uncalibrated appearance'}
 for name,g in parts.items():
  if name.endswith('Rim') or name=='Bridge':
   mask=proposals[name].copy();lm=np.maximum(proposals['LeftLens'],proposals['RightLens']);mask[lm>0]=0
   if mask.sum()<30:continue
   xy=g.vertices[:,:2].copy();xy[:,1]*=-1;xy=xy*k+off;lo=np.maximum(np.floor(xy.min(0)-2).astype(int),0);hi=np.minimum(np.ceil(xy.max(0)+2).astype(int),[mask.shape[1]-1,mask.shape[0]-1]);crop=mask[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
   if crop.sum()<20 or min(crop.shape)<2:continue
   rgb=front['image'][lo[1]:hi[1]+1,lo[0]:hi[0]+1,::-1].copy();_,inds=distance_transform_edt(crop==0,return_indices=True);rgb=rgb[inds[0],inds[1]];install(name,rgb,np.clip((xy-lo)/(hi-lo),0,1))
  elif name.endswith('Temple'):
   sm=(side['mask']>0)&(side['ai_mask']>0);x0,y0,x1,y1=side['box'];v=g.vertices;zz=-v[:,2];u=(zz-zz.min())/max(1e-9,np.ptp(zz));xs=np.linspace(x0+(x1-x0)*.25,x0+(x1-x0)*.94,128);xs=(x1+x0-xs) if FLAGS.get('side_flipped',False) else xs;colors=[]
   for x in np.rint(xs).astype(int):
    x=np.clip(x,0,sm.shape[1]-1);px=side['image'][:,x,::-1][sm[:,x]];colors.append(np.median(px,axis=0) if len(px)>1 else [np.nan]*3)
   colors=np.array(colors);good=np.isfinite(colors[:,0]);
   if good.sum()<30:continue
   colors=np.stack([np.interp(np.arange(128),np.flatnonzero(good),colors[good,i]) for i in range(3)],1);install(name,np.tile(colors[None,:,:],(8,1,1)),np.c_[u,np.full(len(u),.5)])
  elif name.endswith('Lens') and front['pair']['source']=='opaque_lobe_gradient_inset':
   mask=proposals[name];v=g.vertices;ys=-v[:,1]*k+off[1];lo,hi=ys.min(),ys.max();colors=[];er=cv2.erode(mask,np.ones((11,11),np.uint8))
   for y in np.rint(np.linspace(lo,hi,128)).astype(int):
    y=int(np.clip(y,0,mask.shape[0]-1));px=front['image'][y,:,::-1][er[y]>0];colors.append(np.percentile(px,65,axis=0) if len(px)>4 else [np.nan]*3)
   colors=np.array(colors);good=np.isfinite(colors[:,0]);
   if good.sum()<30:continue
   colors=np.stack([np.interp(np.arange(128),np.flatnonzero(good),colors[good,i]) for i in range(3)],1);install(name,np.tile(colors[:,None,:],(1,8,1)),np.c_[np.full(len(ys),.5),np.clip((ys-lo)/max(1e-9,hi-lo),0,1)],.65)
 j['asset']['generator']='Jigu V8.2 experimental';j['extras']['photo_texture_v82']=records;j['extras']['anatomical_identity_verified']=False;j['extras']['photorealism_verified']=False;buf.extend(b'\0'*((-len(buf))%4));j['buffers'][0]['byteLength']=len(buf);raw=json.dumps(j,separators=(',',':')).encode();raw+=b' '*((-len(raw))%4);Path(path).write_bytes(struct.pack('<4sII',b'glTF',2,28+len(raw)+len(buf))+struct.pack('<II',len(raw),0x4e4f534a)+raw+struct.pack('<II',len(buf),0x004e4942)+buf);meta['glb_sha256']=sha(path);meta['photo_texture_v82']=records;write(Path(path).with_suffix('.fit.json'),meta);return meta

def patch82(path,a,parts,pivots,front,side,width):
 meta=old.patch81(path,a,parts,pivots,front,side,width);return textures(path,parts,front,side,meta,Path(path).parent)
def reconstruct82(paths,templates,out,ai,declared_front=None):
 global GUIDE,FLAGS,EVIDENCE
 GUIDE=declared_front;FLAGS={};EVIDENCE=[];old.AI=ai;old.CURRENT=None;base.observe=old.observe81;base.classify=classify82;base.ranking=old.rank81;base.native_parts=native82;base.patch_export=patch82
 try:
  r=base.reconstruct(paths,templates,out,max_templates=len(templates));r.update(view_evidence=EVIDENCE,view_decision=FLAGS.copy(),declared_front=declared_front,AI_task='binary temple only + geometry-derived component proposals',production_ready=False);write(Path(out)/'report.json',r);return r
 finally:base.observe=old.ORIGINAL_OBSERVE;base.classify=old.base_classify;base.ranking=old.ORIGINAL_RANK;base.native_parts=old.ORIGINAL_NATIVE;base.patch_export=old.ORIGINAL_PATCH
