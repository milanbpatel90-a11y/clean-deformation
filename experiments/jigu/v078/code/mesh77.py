"""V7.7 image-guided diagnostic only. No verified camera, side data or physical GT."""
import json,struct,io
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter,zoom
from PIL import Image
from mesh76 import *
from run76 import roundtrip

def contour(points,n=128):
    p=np.asarray(points,float);p[:,1]*=-1
    if not np.isfinite(p).all() or len(p)<8:raise ValueError('invalid contour')
    d=p-(p.min(0)+p.max(0))/2;th=np.arctan2(d[:,1],d[:,0]);ix=np.argsort(th);th=th[ix];rad=np.linalg.norm(d[ix],axis=1)
    if np.min(np.diff(th))<1e-5:raise ValueError('duplicate radial direction')
    ang=np.linspace(-np.pi,np.pi,n,endpoint=False);val=CubicSpline(np.r_[th,th[0]+2*np.pi],np.r_[rad,rad[0]],bc_type='periodic')((ang-th[0])%(2*np.pi)+th[0]);q=np.c_[np.cos(ang),np.sin(ang)]*val[:,None]
    q=(q-(q.min(0)+q.max(0))/2)/np.ptp(q,axis=0)*[50,44]
    if not Polygon(q).is_valid:raise ValueError('invalid interpolated polygon')
    return q

def bridge_solid(q,zhalf=1.9):
    p=Polygon(q)
    if not p.is_valid or p.area<1:raise ValueError('invalid bridge')
    v=[];f=[]
    def tri(a,b,c):f.append([len(v),len(v)+1,len(v)+2]);v.extend([a,b,c])
    for z in [-zhalf,zhalf]:
        for t in constrained_delaunay_triangles(p).geoms:tri(*[[x,y,z] for x,y in list(t.exterior.coords)[:3]])
    for a,b in zip(q,np.roll(q,-1,axis=0)):
        A=[*a,-zhalf];B=[*b,-zhalf];C=[*b,zhalf];D=[*a,zhalf];tri(A,B,C);tri(A,C,D)
    return mesh(v,f)

def build77(a,ref):
    parts,mats,pivots,curves,details,seats=build(a,drop_mm=8.)
    for n in ['Left','Right']:
        sign=np.sign(parts[n+'Lens'].vertices[:,0].mean());key='lens_image_right' if sign>0 else 'lens_image_left'
        q=contour(ref[key])+[sign*34.5,0];parts[n+'Lens']=tube([np.c_[q,np.full(len(q),z)] for z in [-.375,-.025]])
        parts[n+'Rim'],_,_=ring_from_lens(q,np.array([sign*34.5,0]),3.)
        # Design prior, not measured hinge location. Keep original root alignment.
        shift=np.array([0.,12.,0.]);
        for k in ['Temple','Hinge']:parts[n+k].apply_translation(shift)
        pivots[n]=(np.array(pivots[n])+shift).tolist();curves[n]+=shift
    p=np.asarray(ref['bridge_polygon'],float);q=np.c_[(p[:,0]-487)*.145,(249-p[:,1])*.145];parts['Bridge']=bridge_solid(q)
    return parts,mats,pivots,curves,details

def texture(ref,size=512):
    rng=np.random.default_rng(77);low=zoom(rng.random((17,17)),size/17,order=3)[:size,:size];high=gaussian_filter(rng.random((size,size)),2)
    v=np.clip((low-.36)*1.7+(high-.5)*.4,0,1)**1.7;pal=np.array(ref['palette_srgb'],float);u=v*(len(pal)-1);k=np.minimum(u.astype(int),len(pal)-2);f=u-k;rgb=pal[k]*(1-f[:,:,None])+pal[k+1]*f[:,:,None];out=io.BytesIO();Image.fromarray(rgb.astype('uint8')).save(out,format='PNG');return out.getvalue()

def patch_glb(path,parts,ref):
    raw=Path(path).read_bytes();n=struct.unpack_from('<I',raw,12)[0];j=json.loads(raw[20:20+n]);b=bytearray(raw[28+n:]);b=b[:j['buffers'][0]['byteLength']]
    def view(x,target=None):
        b.extend(b'\0'*((-len(b))%4));o=len(b);b.extend(x);v={'buffer':0,'byteOffset':o,'byteLength':len(x)}
        if target:v['target']=target
        j['bufferViews'].append(v);return len(j['bufferViews'])-1
    j['images']=[{'bufferView':view(texture(ref)),'mimeType':'image/png'}];j['textures']=[{'source':0,'sampler':0}];j['samplers']=[{'wrapS':10497,'wrapT':10497,'magFilter':9729,'minFilter':9729}]
    j['materials']=[{'name':'Procedural tortoiseshell approximation','pbrMetallicRoughness':{'baseColorFactor':[1,1,1,1],'baseColorTexture':{'index':0},'metallicFactor':0.,'roughnessFactor':.24}}, {'name':'Clear lens visual approximation','pbrMetallicRoughness':{'baseColorFactor':[.93,.97,1,.09],'metallicFactor':0.,'roughnessFactor':.10},'alphaMode':'BLEND','doubleSided':True},{'name':'Metal hardware approximation','pbrMetallicRoughness':{'baseColorFactor':[.55,.53,.49,1],'metallicFactor':.75,'roughnessFactor':.34}}]
    for m in j['meshes']:
        name=m['name'];p=m['primitives'][0];v=parts[name].vertices
        if name.endswith('Lens'):p['material']=1
        elif name.endswith('Hinge'):p['material']=2
        else:
            p['material']=0;uv=np.c_[v[:,2]/72,v[:,1]/58] if name.endswith('Temple') else np.c_[v[:,0]/72,v[:,1]/58];uv=uv.astype('<f4');j['accessors'].append({'bufferView':view(uv.tobytes(),34962),'componentType':5126,'count':len(uv),'type':'VEC2'});p['attributes']['TEXCOORD_0']=len(j['accessors'])-1
    j['asset']['generator']='Jigu V7.7 front-guided diagnostic';j['extras'].update({'status':'diagnostic_only','front_contour':'manual approximate trace from web preview','photo_reconstruction':False,'multi_view_reconstruction':False,'material':'procedural approximation, not recovered texture','missing_adjustable_nosepads':True})
    b.extend(b'\0'*((-len(b))%4));j['buffers'][0]['byteLength']=len(b);r=json.dumps(j,separators=(',',':')).encode();r+=b' '*((-len(r))%4);Path(path).write_bytes(struct.pack('<4sII',b'glTF',2,28+len(r)+len(b))+struct.pack('<II',len(r),0x4e4f534a)+r+struct.pack('<II',len(b),0x004e4942)+b)

def main(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True);a=Asset(root/'templates/round_acetate.glb');ref=json.loads((root/'reference.json').read_text());parts,mats,pivots,curves,details=build77(a,ref);path=out/'Jigu_V77_Front_Guided_Diagnostic.glb';export(a,parts,mats,pivots,path);patch_glb(path,parts,ref);rt=roundtrip(path,parts);val=validate(parts);report={'version':'7.7.0','reference':ref,'geometry':dimensions(parts,details),'temples':details,'hinge_helpers_mm':pivots,'centerlines_mm':{k:v.tolist() for k,v in curves.items()},'validation':val,'roundtrip':rt,'sha256':sha(path),'production_ready':False,'limitations':['Manual approximate front contours; no image bytes locally','No verified side or oblique images, camera pose or anatomical side','8 mm additional temple drop and 12 mm raised hinges are design priors','Procedural texture; not exact material or pattern','Nose pads and spring mechanisms absent','Expected contact pairs and containment/clearance not certified','Catalog dimensions not physical GT','Commercial asset rights not verified']};(out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps({k:report[k] for k in ['geometry','production_ready']},indent=2));print('flags',val['intra_component_flags'],val['unexpected_cross_component_flags']);return report
if __name__=='__main__':
    import sys
    main(*sys.argv[1:3])
