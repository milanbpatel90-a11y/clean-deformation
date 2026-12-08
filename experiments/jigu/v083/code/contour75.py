"""Experimental shared front contour deformation and external-width calibration."""
from mesh74 import *
import copy
THETA=np.linspace(0,2*np.pi,128,endpoint=False)
def hull(v):return v[ConvexHull(v).vertices]
def radial(poly,c):
 p=np.asarray(poly,float)-c;e=np.roll(p,-1,axis=0)-p
 cross=lambda a,b:a[...,0]*b[...,1]-a[...,1]*b[...,0]
 if cv2.pointPolygonTest(np.asarray(poly,np.float32),tuple(map(float,c)),False)<=0:raise ValueError('center outside contour')
 out=[]
 for t in THETA:
  d=np.array([np.cos(t),np.sin(t)]);den=cross(d,e);g=abs(den)>1e-10;u=cross(p,d)[g]/den[g];r=cross(p,e)[g]/den[g];hits=np.sort(r[(u>=-1e-8)&(u<=1+1e-8)&(r>1e-8)]);hits=hits[np.r_[True,np.diff(hits)>1e-5]] if len(hits) else hits
  if len(hits)!=1:raise ValueError('ambiguous radial contour')
  out.append(hits[0])
 return np.array(out)
def center(p):
 m=cv2.moments(np.asarray(p,np.float32));return np.array([m['m10'],m['m01']])/m['m00']
def source_polys(a):return [hull(a.mesh[n][0][:,:2]) for n in lens_names(a)]
def target_native(a,obs):
 p=np.asarray(obs,float).copy();p[:,:,1]*=-1;lo=p.reshape(-1,2).min(0);hi=p.reshape(-1,2).max(0);return (p-(lo+hi)/2)/(hi[0]-lo[0])*a.registry()['lens_span']+np.array(a.registry()['origin'])[:2]
def ranking(a,obs):
 r=np.concatenate([chamfer(resample(x,96,True),resample(y,96,True)) for x,y in zip(source_polys(a),target_native(a,obs))]);return float(np.sqrt(np.mean(r*r))/a.registry()['lens_span'])
class Warp:
 def __init__(self,a,obs):
  self.a=a;self.target=target_native(a,obs);self.src=source_polys(a);self.maps=[]
  for p,q in zip(self.src,self.target):
   c,d=center(p),center(q);r,t=radial(p,c),radial(q,d);ratio=t/r
   if ratio.min()<.60 or ratio.max()>1.55:raise ValueError('radial ratio out of bounds')
   self.maps.append((c,d,r,t))
  self.x0=self.src[0][:,0].max();self.x1=self.src[1][:,0].min()
  if self.x1-self.x0<1:raise ValueError('invalid lens gap')
 def xy(self,x):
  out=[]
  for c,d,r,t in self.maps:
   v=x-c;rho=np.linalg.norm(v,axis=1);ang=np.mod(np.arctan2(v[:,1],v[:,0]),2*np.pi);rr=np.interp(ang,np.r_[THETA,2*np.pi],np.r_[r,r[0]]);tt=np.interp(ang,np.r_[THETA,2*np.pi],np.r_[t,t[0]]);nr=rho+np.minimum(rho/rr,1)*(tt-rr);out.append(d+v*(nr/np.maximum(rho,1e-12))[:,None]);out[-1][rho<1e-12]=d
  w=np.clip((x[:,0]-self.x0)/(self.x1-self.x0),0,1);w=w*w*(3-2*w);return out[0]*(1-w[:,None])+out[1]*w[:,None]
 def apply(self):
  a=self.a;q={};helpers={n:np.r_[self.xy(p[None,:2])[0],p[2]] for n,p in a.helper.items()}
  for n,(v,f,p) in a.mesh.items():
   x=v.astype(float).copy();mapped=self.xy(x[:,:2])
   if n.endswith('Temple'):
    pv=np.asarray(a.registry()['sides'][n[:-6]]['pivot']);delta=self.xy(pv[None,:2])[0]-pv[:2];depth=np.clip((pv[2]-x[:,2])/max(1,pv[2]-x[:,2].min()),0,1);w=np.clip((depth-.06)/.24,0,1);w=w*w*(3-2*w);mapped=mapped*(1-w[:,None])+(x[:,:2]+delta)*w[:,None]
   x[:,:2]=mapped;q[n]=x
  return q,helpers
def checks(a,q):
 b=a.validate(q);deg=rev=0
 for n,(v,f,p) in a.mesh.items():
  if n=='Frame':continue
  old=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]);new=np.cross(q[n][f[:,1]]-q[n][f[:,0]],q[n][f[:,2]]-q[n][f[:,0]]);deg+=int((np.linalg.norm(new,axis=1)<1e-8).sum());rev+=int((np.sum(old*new,axis=1)<0).sum())
 return {**b,'zero_area_triangles':deg,'face_normal_reversal_count':rev,'pass_local_checks':not(b['invalid_parts'] or deg or rev),'official_validator_run':False,'intersection_test_run':False}
def ious(a,q,target):
 p=np.vstack([*target,*[q[n][:,:2] for n in lens_names(a)]]);lo=p.min(0)-2;s=700/max(np.ptp(p[:,0]),np.ptp(p[:,1]));shape=tuple(np.ceil((p.max(0)-lo)*s+4).astype(int)[::-1]);out=[];pix=lambda x:np.rint((x-lo)*s).astype(np.int32)
 for n,t in zip(lens_names(a),target):
  m=np.zeros(shape,np.uint8);g=m.copy()
  for tri in pix(q[n][:,:2])[a.mesh[n][1]]:cv2.fillConvexPoly(m,tri,1)
  cv2.fillPoly(g,[pix(t)],1);out.append(float(np.logical_and(m,g).sum()/max(1,np.logical_or(m,g).sum())))
 return out
def warp_asset(a,q,h):
 b=copy.copy(a);b.mesh={n:(q[n],f,p) for n,(v,f,p) in a.mesh.items()};b.helper=h
 if hasattr(b,'_registry'):del b._registry
 return b
def dimensions(a,q):
 front=np.vstack([q[n] for n in ['LeftRim','RightRim','Bridge']]);l,r=[q[n] for n in lens_names(a)]
 return {'front_width':float(np.ptp(front[:,0])),'lens_width_image_left':float(np.ptp(l[:,0])),'lens_width_image_right':float(np.ptp(r[:,0])),'lens_height_image_left':float(np.ptp(l[:,1])),'lens_height_image_right':float(np.ptp(r[:,1])),'inter_lens_horizontal_gap':float(r[:,0].min()-l[:,0].max()),'temple_depth_span_left_named':float(np.ptp(q['LeftTemple'][:,2])),'temple_depth_span_right_named':float(np.ptp(q['RightTemple'][:,2]))}
def calibrate(a,q,measurement):
 if measurement.get('verified') is not True or measurement.get('units')!='mm' or not str(measurement.get('evidence_id','')).strip():raise ValueError('verified external width required')
 width=float(measurement['front_width'])
 if not np.isfinite(width) or not 80<=width<=190:raise ValueError('implausible width')
 k=width/dimensions(a,q)['front_width'];scaled={n:v*k for n,v in q.items()};d=dimensions(a,scaled);errors={}
 for n,v in measurement.get('independent_dimensions',{}).items():
  if n=='front_width' or n not in d or not np.isfinite(float(v)) or float(v)<=0:raise ValueError('invalid independent dimension')
  errors[n]={'reference_mm':float(v),'mesh_mm':d[n],'absolute_error_mm':abs(d[n]-float(v))}
 return scaled,{'scale':k,'dimensions_mm':d,'independent_checks':errors,'production_ready':False,'calibration_type':'single_width_not_camera_calibration','evidence_id':measurement['evidence_id']}
