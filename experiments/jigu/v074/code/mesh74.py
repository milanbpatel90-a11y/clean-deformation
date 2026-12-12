"""Experimental mesh fitting. No inferred metric scale or production exports."""
import hashlib,json,struct,copy
from pathlib import Path
from collections import Counter
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from itertools import permutations
from solver73 import project,chamfer,resample,lens_pair,path_residual,decision

REQUIRED=['Frame','LeftRim','RightRim','Bridge','LeftLens','RightLens','LeftTemple','RightTemple','LeftHinge','RightHinge']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))
class Asset:
 def __init__(self,path):
  self.path=Path(path);b=self.path.read_bytes();magic,ver,total,n,kind=struct.unpack_from('<4sIIII',b);assert (magic,ver,total,kind)==(b'glTF',2,len(b),0x4e4f534a)
  self.j=json.loads(b[20:20+n]); size,typ=struct.unpack_from('<II',b,20+n);assert typ==0x004e4942 and 28+n+size==len(b);self.buf=bytearray(b[28+n:]);self.mesh={};self.nodes={};self.helper={}
  assert not self.j.get('extensionsRequired') and not self.j.get('skins') and not self.j.get('animations')
  for idx,node in enumerate(self.j['nodes']):
   name=node.get('name','');assert name not in self.nodes;self.nodes[name]=idx
   if 'mesh' not in node:
    if name.startswith('LM_'):
     m=np.array(node.get('matrix',np.eye(4).T.ravel()),float).reshape(4,4).T;assert np.allclose(m[:3,:3],np.eye(3));self.helper[name]=m[:3,3]
    else:assert not any(k in node for k in ['matrix','translation','rotation','scale'])
    continue
   assert not any(k in node for k in ['matrix','translation','rotation','scale','children','skin']);m=self.j['meshes'][node['mesh']];assert len(m['primitives'])==1;p=m['primitives'][0];assert p.get('mode',4)==4 and 'targets' not in p
   v=self.read(p['attributes']['POSITION']);f=self.read(p['indices']).reshape(-1,3).astype(int);assert v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all() and f.min()>=0 and f.max()<len(v);self.mesh[name]=(v,f,p)
  assert all(k in self.mesh for k in REQUIRED)
  # Reject shared writable accessors rather than modifying another primitive silently.
  a=[p['attributes'][k] for _,_,p in self.mesh.values() for k in ['POSITION','NORMAL'] if k in p['attributes']];assert len(a)==len(set(a))
 def read(self,i):
  a=self.j['accessors'][i];v=self.j['bufferViews'][a['bufferView']];assert not a.get('sparse') and v.get('buffer',0)==0 and not a.get('normalized');dt={5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']];d={'SCALAR':1,'VEC2':2,'VEC3':3}[a['type']];assert v.get('byteStride',np.dtype(dt).itemsize*d)==np.dtype(dt).itemsize*d
  return np.frombuffer(self.buf,dtype=dt,count=a['count']*d,offset=v.get('byteOffset',0)+a.get('byteOffset',0)).copy().reshape(-1,d)
 def write(self,j,buf,i,x):
  a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];assert a['componentType']==5126;x=np.asarray(x,dtype='<f4');assert x.shape==(a['count'],3) and np.isfinite(x).all();o=v.get('byteOffset',0)+a.get('byteOffset',0);buf[o:o+x.nbytes]=x.tobytes();a['min']=x.min(0).tolist();a['max']=x.max(0).tolist()
 def overlap(self):
  def key(n):
   v,f,_=self.mesh[n];return Counter(tuple(sorted(tuple(x) for x in tri)) for tri in v[f].round(5))
  f=key('Frame');u=key('LeftRim')+key('RightRim')+key('Bridge');return {'aggregate_triangles':sum(f.values()),'exact_duplicate_triangles':sum((f&u).values()),'exact_alias':f==u}
 def registry(self):
  if hasattr(self,"_registry"):return self._registry
  a={};names=['Left','Right'];lens=np.vstack([self.mesh[n+'Lens'][0] for n in names]);span=float(np.ptp(lens[:,0]));origin=(lens.max(0)+lens.min(0))/2
  for n in names:
   v=self.mesh[n+'Temple'][0];h=self.mesh[n+'Hinge'][0];pivot=self.helper.get('LM_'+n+'Hinge',h.mean(0));# centroid fallback not verified physical pivot
   front=np.max(v[:,2]);back=np.min(v[:,2]);assert front>back;tip=v[v[:,2]<=back+max(.5,.015*(front-back))].mean(0)
   a[n]={'pivot':pivot.tolist(),'pivot_source':'named_helper_unverified' if 'LM_'+n+'Hinge' in self.helper else 'hinge_vertex_centroid_unverified','tip_candidate':tip.tolist(),'temple_z_extent':float(front-back),'lens_bounds':[self.mesh[n+'Lens'][0].min(0).tolist(),self.mesh[n+'Lens'][0].max(0).tolist()]}
  self._registry={'source_sha256':sha(self.path),'source_file':self.path.name,'state':'experimental_draft','native_units':'mm_assumed_from_descriptor','anatomical_identity_verified':False,'parts':{n:{'vertices':len(v),'triangles':len(f),'bounds':[v.min(0).tolist(),v.max(0).tolist()]} for n,(v,f,p) in self.mesh.items()},'overlap':self.overlap(),'sides':a,'origin':origin.tolist(),'lens_span':span}
  return self._registry
 def deform(self,z):
  # z=[vertical scale, left length factor, right length factor, left drop, right drop, left splay,right splay]. All other coordinates preserved; native units.
  z=np.asarray(z,float);assert z.shape==(7,) and np.isfinite(z).all() and np.all(z>=[.65,.75,.75,-.10,-.10,-.08,-.08]) and np.all(z<=[1.45,1.25,1.25,.18,.18,.08,.08]);r=self.registry();span=r['lens_span'];origin=np.array(r['origin']);out={}
  for n,(v,f,p) in self.mesh.items():
   q=v.astype(float).copy();q[:,1]=origin[1]+z[0]*(q[:,1]-origin[1]);
   if n in ['LeftTemple','RightTemple']:
    k=0 if n.startswith('Left') else 1;pv=np.array(r['sides'][n[:-6]]['pivot']);t=np.clip((pv[2]-v[:,2])/max(1,pv[2]-v[:,2].min()),0,1);t=np.maximum(0,(t-.06)/.94);q[:,2]-=(z[1+k]-1)*(pv[2]-v[:,2])*t;q[:,1]-=z[3+k]*span*t*t;q[:,0]+=np.sign(pv[0])*z[5+k]*span*t
   out[n]=q
  return out
 def validate(self,q):
  issues=[];mins=[];maxs=[]
  for n,(v,f,p) in self.mesh.items():
   a=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1);x=q[n];b=np.linalg.norm(np.cross(x[f[:,1]]-x[f[:,0]],x[f[:,2]]-x[f[:,0]]),axis=1);good=a>1e-8;rat=b[good]/a[good];mins.append(float(rat.min()));maxs.append(float(rat.max()));
   if not np.isfinite(x).all() or np.any(b[good]<1e-8) or np.any(rat<.2) or np.any(rat>5):issues.append(n)
  # nearest vertex hinge distance before/after: only a diagnostic, not actual joint separation.
  from scipy.spatial.distance import cdist
  h={n:{'before':float(cdist(self.mesh[n+'Temple'][0],self.mesh[n+'Hinge'][0]).min()),'after':float(cdist(q[n+'Temple'],q[n+'Hinge']).min())} for n in ['Left','Right']}
  return {'area_ratio_min':min(mins),'area_ratio_max':max(maxs),'invalid_parts':issues,'hinge_nearest_vertex_distance_native':h,'topology_unchanged':True,'self_intersection_checked':False,'production_ready':False}
 def export_diagnostic(self,q,path):
  assert self.overlap()['exact_alias'],'aggregate must be reviewed before export';mat=self.j['materials'][self.mesh['Frame'][2]['material']];assert mat.get('alphaMode')=='BLEND' and mat['pbrMetallicRoughness']['baseColorFactor'][3]==0,'only transparent aggregate aliases may be suppressed';assert not self.validate(q)['invalid_parts'];j=copy.deepcopy(self.j);buf=bytearray(self.buf)
  # Remove aggregate node from active hierarchy only; retain source geometry and material tables.
  ix=self.nodes['Frame'];
  for scene in j['scenes']:scene['nodes']=[i for i in scene['nodes'] if i!=ix]
  for node in j['nodes']:
   if 'children' in node:node['children']=[i for i in node['children'] if i!=ix]
  # glTF native metres; source coordinates documented as mm. Update helper translation and normals.
  for n,(v,f,p) in self.mesh.items():
   x=q[n]*.001;self.write(j,buf,p['attributes']['POSITION'],x)
   if 'NORMAL' in p['attributes']:
    t=x[f];fn=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);norm=np.zeros_like(x)
    for k in range(3):np.add.at(norm,f[:,k],fn)
    length=np.linalg.norm(norm,axis=1);valid=length>1e-15;norm[valid]/=length[valid,None];norm[~valid]=self.read(p['attributes']['NORMAL'])[~valid];self.write(j,buf,p['attributes']['NORMAL'],norm)
  for n,pv in self.helper.items():
   # same global vertical scaling as hinge geometry, inferred from deformed hinge centroid
   side=n.removeprefix('LM_').removesuffix('Hinge');shift=q[side+'Hinge'].mean(0)-self.mesh[side+'Hinge'][0].mean(0);node=j['nodes'][self.nodes[n]];node['matrix'][12:15]=((pv+shift)*.001).tolist()
  j.setdefault('extras',{}).update({'jigu_status':'diagnostic_only_not_production','source_sha256':sha(self.path),'physical_product_calibration':False});raw=json.dumps(j,separators=(',',':')).encode();raw+=b' '*((-len(raw))%4);buf+=b'\0'*((-len(buf))%4);Path(path).write_bytes(struct.pack('<4sII',b'glTF',2,28+len(raw)+len(buf))+struct.pack('<II',len(raw),0x4e4f534a)+raw+struct.pack('<II',len(buf),0x004e4942)+buf)

def normalized(a,q):
 r=a.registry();o=np.array(r['origin']);s=r['lens_span'];return {n:(x-o)*[1,-1,-1]/s for n,x in q.items()}
def contour(x,p):
 xy=project(x,p);return resample(xy[ConvexHull(xy).vertices],48,True)
def curves(a,q):
 # Sample mesh cross sections at source depth bands. No invented points beyond observed mesh extent.
 out=[]
 for side in sorted(['Left','Right'],key=lambda n:a.mesh[n+'Lens'][0][:,0].mean()):
  n=side+'Temple';v=a.mesh[n][0];x=q[n];d=v[:,2];bins=np.linspace(d.max(),d.min(),13);c=[]
  for b in bins:
   k=np.argsort(abs(d-b))[:max(4,len(d)//12)];c.append(x[k].mean(0))
  out.append(resample(np.array(c),32))
 return np.array(out)
def lens_names(a):return sorted(['LeftLens','RightLens'],key=lambda n:a.mesh[n][0][:,0].mean())
def lens_error(a,q,obs,p):return np.concatenate([chamfer(contour(q[n],p),obs[i]) for i,n in enumerate(lens_names(a))])
def fit(a,front,ob,op,sp):
 # front aspect ratio is image-space only. Both signs/arm permutations retained.
 n=lens_names(a);base=np.array([1.,1.,1.,0.,0.,0.,0.]);q=normalized(a,a.deform(base));width=np.ptp(front.reshape(-1,2)[:,0]);height=np.mean([np.ptp(x[:,1]) for x in front]);orig=np.mean([np.ptp(q[k][:,1]) for k in n]);base[0]=np.clip(height/width/orig,.651,1.449)
 q=normalized(a,a.deform(base));frontpose=[0,0,0,np.log(width),*front.reshape(-1,2).mean(0)];frontres=lens_error(a,q,front,frontpose);opts=[]
 for sign in [-1,1]:
  cen=ob.reshape(-1,2).mean(0);pose0=[0,sign*.55,0,np.log(np.ptp(ob.reshape(-1,2)[:,0])),*cen];lo=[-.65,-1.35 if sign<0 else .02,-.65,-3,-2,-2];hi=[.65,-.02 if sign<0 else 1.35,.65,2,2,2];f=least_squares(lambda p:lens_error(a,q,ob,p),pose0,bounds=(lo,hi),max_nfev=100,loss='soft_l1',f_scale=.015);obpose=f.x;obres=lens_error(a,q,ob,obpose)
  for si in [-1,1]:
   for pa in permutations(range(2)):
    for pb in permutations(range(2)):
     ss=max(.2,np.mean([np.linalg.norm(p[-1]-p[0]) for p in sp]));s0=np.array([0.,si*1.35,0.,np.log(ss),0.,0.]);s0[4:]=np.concatenate(sp).mean(0)-project(curves(a,q),s0).reshape(-1,2).mean(0)
     low=np.array([.75,.75,-.10,-.10,-.08,-.08,-.65,-1.65 if si<0 else .95,-.65,-3,-2,-2]);high=np.array([1.25,1.25,.18,.18,.08,.08,.65,-.95 if si<0 else 1.65,.65,2,2,2]);x0=np.clip(np.r_[base[1:],s0],low+1e-6,high-1e-6)
     def fun(x,prior=True):
      # faster centerline deformation directly on already computed base curves using same depth-dependent warp as vertices, recompute actual cross sections for final diagnostic.
      shape=np.r_[base[0],x[:6]];qq=normalized(a,a.deform(shape));c=curves(a,qq);r1=path_residual(project(c,obpose),op,pa);r2=path_residual(project(c,x[6:]),sp,pb);return np.r_[r1,r2,.035*(x[:6]-base[1:])] if prior else (r1,r2)
     sol=least_squares(fun,x0,bounds=(low,high),max_nfev=85,loss='soft_l1',f_scale=.02,ftol=1e-4);r1,r2=fun(sol.x,False);score=float(np.sqrt(np.mean(np.r_[r1,r2]**2)));opts.append({'score':score,'oblique_rmse':float(np.sqrt(np.mean(r1*r1))),'side_rmse':float(np.sqrt(np.mean(r2*r2))),'front_lens_rmse':float(np.sqrt(np.mean(frontres**2))),'oblique_lens_rmse':float(np.sqrt(np.mean(obres**2))),'shape':np.r_[base[0],sol.x[:6]].tolist(),'oblique_pose':obpose.tolist(),'side_pose':sol.x[6:].tolist(),'front_pose':list(map(float,frontpose)),'oblique_assignment':list(pa),'side_assignment':list(pb),'converged':bool(sol.success),'parameters_at_bound':int(np.sum(np.minimum(sol.x-low,high-sol.x)<1e-4))})
 return sorted(opts,key=lambda x:x['score'])
