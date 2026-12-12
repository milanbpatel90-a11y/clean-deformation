"""V7.6 catalog-driven round-acetate prototype. Millimetres internally; GLB metres.
Not photo reconstruction, physical ground truth, or production certification.
"""
import json, struct, hashlib, itertools
from pathlib import Path
import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.spatial.distance import cdist
from shapely import Polygon, constrained_delaunay_triangles
from mesh74 import Asset, sha
from validate75 import screen, triangle_overlap

TARGET={'front_width':125.,'lens_width':50.,'lens_height':44.,'bridge_width':19.,'LeftTemple':145.,'RightTemple':145.,'rim_thickness_estimate':3.}
SOURCE='https://www.zennioptical.com/p/acetate-round-eyeglass-frames/P1012/P101235'

def mesh(v,f):
    m=trimesh.Trimesh(np.asarray(v,float),np.asarray(f,int),process=False)
    m.merge_vertices(digits_vertex=7);m.remove_unreferenced_vertices();m.fix_normals(multibody=True)
    if not m.is_watertight or not m.is_winding_consistent or m.volume<=0: raise ValueError('invalid reconstructed shell')
    return m

def rings_surface(rings):
    n=len(rings[0]); assert all(len(r)==n for r in rings)
    v=np.vstack(rings);f=[]
    for k in range(len(rings)-1):
        for i in range(n):
            a=k*n+i;b=k*n+(i+1)%n;c=b+n;d=a+n;f.extend([[a,b,c],[a,c,d]])
    return v,f

def tube(rings):
    v,f=rings_surface(rings);n=len(rings[0]);k=(len(rings)-1)*n;v=np.vstack([v,rings[0].mean(0),rings[-1].mean(0)])
    for i in range(n):f.extend([[len(v)-2,(i+1)%n,i],[len(v)-1,k+i,k+(i+1)%n]])
    return mesh(v,f)

def ring_from_lens(poly,center,wall,seat=.2,z=2.175):
    # Source round lens angular sample, preserve actual source shape with calibrated XY scale.
    # Estimated 3 mm from lens edge to outer edge at axial extrema; actual radial shell includes seat.
    d=poly-center;rx,ry=np.max(abs(d),axis=0);inner=center+d*(np.array([rx,ry])-seat)/[rx,ry];outer=center+d*(np.array([rx,ry])+wall)/[rx,ry]
    # Closed 4-sided annular cross-section, no separate tangent endpiece shell.
    rings=[np.c_[outer,np.full(len(poly),z)],np.c_[inner,np.full(len(poly),z)],np.c_[inner,np.full(len(poly),-z)],np.c_[outer,np.full(len(poly),-z)]]
    v,f=rings_surface(rings+[rings[0]]);return mesh(v,f),inner,outer

def hinge_union(m,shift):
    # Exact for this archived asset: rectangular housing with fully contained cylindrical pin cross-section.
    shells=sorted(m.split(only_watertight=False),key=lambda q:len(q.vertices)); box,pin=shells
    if len(box.vertices)!=8 or len(pin.vertices)!=22:raise ValueError('unexpected hinge topology')
    blo,bhi=box.bounds;plo,phi=pin.bounds; pts=pin.vertices[np.isclose(pin.vertices[:,1],plo[1])][:,[0,2]]
    from scipy.spatial import ConvexHull
    pinpoly=Polygon(pts[ConvexHull(pts).vertices]);rect=Polygon([(blo[0],blo[2]),(bhi[0],blo[2]),(bhi[0],bhi[2]),(blo[0],bhi[2])]);assert rect.contains(pinpoly) and plo[1]<blo[1]<bhi[1]<phi[1]
    v=[];f=[]
    def tri(t):f.append([len(v),len(v)+1,len(v)+2]);v.extend(t)
    def point(p,y):return [p[0],y,p[1]]
    def cap(poly,y):
        for t in constrained_delaunay_triangles(poly).geoms:tri([point(p,y) for p in list(t.exterior.coords)[:3]])
    def wall(poly,y0,y1):
        pp=list(poly.exterior.coords)[:-1]
        for a,b in zip(pp,pp[1:]+pp[:1]):
            q=[point(a,y0),point(b,y0),point(b,y1),point(a,y1)];tri([q[0],q[1],q[2]]);tri([q[0],q[2],q[3]])
    wall(rect,blo[1],bhi[1]);wall(pinpoly,plo[1],blo[1]);wall(pinpoly,bhi[1],phi[1]);cap(rect.difference(pinpoly),blo[1]);cap(rect.difference(pinpoly),bhi[1]);cap(pinpoly,plo[1]);cap(pinpoly,phi[1]);out=mesh(np.asarray(v)+shift,f);return out

def temple(v,shift,pivot,target,stations=65,drop_mm=0.,splay_mm=0.):
    # Archive verified 4 rings x 10 vertices + 2 cap centres. Interpolation preserves root cross-section.
    if v.shape!=(42,3) or not 17<=stations<=129:raise ValueError('unsupported temple layout')
    if not 124<=target<=162 or abs(drop_mm)>12 or abs(splay_mm)>8:raise ValueError('unsafe temple targets')
    orig=v[:40].reshape(4,10,3).astype(float);c=orig.mean(1);p=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))];p/=p[-1]
    t=np.unique(np.r_[np.linspace(0,1,stations),p]); interp=PchipInterpolator(p,orig,axis=0)(t);cent=interp.mean(1);pv=np.asarray(pivot)+shift
    # Root translation only, stretch after first native ring interval, smooth C1 onset.
    s=np.clip((t-p[1])/(1-p[1]),0,1);w=s*s*(3-2*s)
    def change(k):
        r=interp.copy();delta=np.zeros_like(cent);delta[:,2]=(cent[:,2]-c[0,2])*(k-1)*w;delta[:,1]=-drop_mm*w*w;delta[:,0]=np.sign(pv[0])*splay_mm*w;r+=delta[:,None,:]+shift;return r
    def length(k):
        q=change(k).mean(1);return float(np.linalg.norm(q[0]-pv)+np.linalg.norm(np.diff(q,axis=0),axis=1).sum())
    k=brentq(lambda k:length(k)-target,.7,1.3);rings=change(k);out=tube(rings);return out,rings.mean(1),{'stations':len(t),'arc_length_mm':length(k),'axial_factor':k,'root_ring_shift_error_mm':float(np.max(np.linalg.norm(rings[0]-orig[0]-shift,axis=1))),'bend_drop_mm':drop_mm,'splay_mm':splay_mm}

def build(a,target=TARGET,drop_mm=0.,splay_mm=0.):
    if a.path.name!='round_acetate.glb' or not a.overlap()['exact_alias']:raise ValueError('only reviewed round acetate prototype supported')
    if target!=TARGET:raise ValueError('V7.6 pilot fixed to audited catalog targets; extend with tests before general use')
    mats={};parts={};pivots={};curves={};details={};seats={}
    for side in ['Left','Right']:
        lens=side+'Lens';v,f,p=a.mesh[lens];sign=np.sign(v[:,0].mean());center=np.array([sign*(target['bridge_width']+target['lens_width'])/2,0.]);old=(v[:,:2].min(0)+v[:,:2].max(0))/2
        q=v.copy().astype(float);q[:,:2]=center+(q[:,:2]-old)*np.array([target['lens_width'],target['lens_height']])/np.ptp(v[:,:2],axis=0);parts[lens]=mesh(q,f)
        assert len(v)==258 and np.allclose(v[:128,2],v[0,2]);poly=q[:128,:2];rim=side+'Rim';parts[rim],inner,outer=ring_from_lens(poly,center,target['rim_thickness_estimate']);seats[side]={'lens_edge_to_inner_rim_radial_mm':[float(np.linalg.norm(poly-inner,axis=1).min()),float(np.linalg.norm(poly-inner,axis=1).max())],'outer_to_inner_radial_mm':[float(np.linalg.norm(outer-inner,axis=1).min()),float(np.linalg.norm(outer-inner,axis=1).max())],'nominal_lens_edge_to_outer_mm':3.,'seat_note':'designed overlap, not machined groove or independent thickness measurement'}
        # Move hinge and the complete temple root together, preserving source relative attachment.
        shift=np.array([sign*(target['front_width']/2-65.),0.,-1.6]);pv=np.array(a.registry()['sides'][side]['pivot']);pivots[side]=(pv+shift).tolist();n=side+'Hinge';v,f,_=a.mesh[n];parts[n]=hinge_union(mesh(v,f),shift)
        n=side+'Temple';v,f,_=a.mesh[n];parts[n],curves[side],details[side]=temple(v,shift,pv,target[n],drop_mm=drop_mm.get(side,0.) if isinstance(drop_mm,dict) else drop_mm,splay_mm=splay_mm.get(side,0.) if isinstance(splay_mm,dict) else splay_mm)
    v,f,_=a.mesh['Bridge'];v=v.copy().astype(float);v[:,0]*=9.25/np.max(abs(v[:,0]));parts['Bridge']=mesh(v,f)
    for n in parts:mats[n]=a.mesh[n][2]['material']
    return parts,mats,pivots,curves,details,seats

def cross_screen(a,b):
    x=a.triangles;y=b.triangles;lo=y.min(1);hi=y.max(1);count=0;examples=[]
    if np.any(a.bounds[1]<b.bounds[0]-1e-8) or np.any(b.bounds[1]<a.bounds[0]-1e-8):return 0,[]
    for i,t in enumerate(x):
        ids=np.flatnonzero(np.all((hi>=t.min(0)-1e-8)&(t.max(0)>=lo-1e-8),axis=1))
        for j in ids:
            if triangle_overlap(t,y[j]):
                count+=1
                if len(examples)<8:examples.append([i,int(j)])
    return count,examples

def validate(parts):
    per={};cross=[]
    for n,m in parts.items():
        s=screen(m.vertices,m.faces);per[n]={'vertices':len(m.vertices),'triangles':len(m.faces),'watertight':bool(m.is_watertight),'winding_consistent':bool(m.is_winding_consistent),'connected_shells':len(m.split(only_watertight=False)),'zero_area_triangles':int((m.area_faces<1e-9).sum()),**s}
    allowed={frozenset((side+a,side+b)) for side in ['Left','Right'] for a,b in [('Rim','Lens'),('Rim','Hinge'),('Hinge','Temple'),('Rim','Temple')]};allowed|={frozenset((s+'Rim','Bridge')) for s in ['Left','Right']}
    for a,b in itertools.combinations(parts,2):
        k,ex=cross_screen(parts[a],parts[b]);cross.append({'parts':[a,b],'surface_contact_or_intersection_pairs':k,'expected_attachment_pair':frozenset((a,b)) in allowed,'examples':ex})
    return {'parts':per,'intra_component_flags':sum(x['nonadjacent_intersect_or_touch_pairs'] for x in per.values()),'cross_component_pairs':cross,'unexpected_cross_component_flags':sum(x['surface_contact_or_intersection_pairs'] for x in cross if not x['expected_attachment_pair']),'cross_screen_limit':'Surface triangles only; no containment, penetration depth, or functional clearance certification. Adjacent intra-component faces excluded. Expected contacts still require review.','production_ready':False}

def export(a,parts,mats,pivots,path):
    # Build fresh compact GLB, no unused aggregate geometry. Source PBR factors preserved; no texture maps in this archive.
    j={'asset':{'version':'2.0','generator':'Jigu V7.6 catalog diagnostic'},'scene':0,'scenes':[{'nodes':[]}],'nodes':[],'meshes':[],'materials':[],'buffers':[{}],'bufferViews':[],'accessors':[],'extras':{'status':'diagnostic_only','source_sha256':sha(a.path),'source_catalog':SOURCE,'physical_ground_truth':False,'photo_reconstruction':False,'units':'metres','missing_adjustable_nosepads':True,'anatomical_identity_verified':False}}
    buf=bytearray();matmap={}
    def acc(arr,typ,ctype,target):
        buf.extend(b'\0'*((-len(buf))%4));o=len(buf);buf.extend(arr.tobytes());j['bufferViews'].append({'buffer':0,'byteOffset':o,'byteLength':arr.nbytes,'target':target});x={'bufferView':len(j['bufferViews'])-1,'componentType':ctype,'count':len(arr),'type':typ}
        if target==34962 and typ=='VEC3':x.update(min=arr.min(0).tolist(),max=arr.max(0).tolist())
        j['accessors'].append(x);return len(j['accessors'])-1
    for n,m in parts.items():
        mid=mats[n]
        if mid not in matmap:matmap[mid]=len(j['materials']);j['materials'].append(a.j['materials'][mid])
        assert not any('Texture' in k for k in j['materials'][matmap[mid]].get('pbrMetallicRoughness',{}))
        p=acc(np.asarray(m.vertices*.001,dtype='<f4'),'VEC3',5126,34962);norm=acc(np.asarray(m.vertex_normals,dtype='<f4'),'VEC3',5126,34962);idx=acc(np.asarray(m.faces.ravel(),dtype='<u4'),'SCALAR',5125,34963)
        j['meshes'].append({'name':n,'primitives':[{'attributes':{'POSITION':p,'NORMAL':norm},'indices':idx,'material':matmap[mid]}]});j['scenes'][0]['nodes'].append(len(j['nodes']));j['nodes'].append({'name':n,'mesh':len(j['meshes'])-1})
    for n,p in pivots.items():j['scenes'][0]['nodes'].append(len(j['nodes']));j['nodes'].append({'name':'LM_'+n+'Hinge','translation':(np.asarray(p)*.001).tolist()})
    buf.extend(b'\0'*((-len(buf))%4));j['buffers'][0]['byteLength']=len(buf);raw=json.dumps(j,separators=(',',':')).encode();raw+=b' '*((-len(raw))%4);Path(path).write_bytes(struct.pack('<4sII',b'glTF',2,28+len(raw)+len(buf))+struct.pack('<II',len(raw),0x4e4f534a)+raw+struct.pack('<II',len(buf),0x004e4942)+buf)

def dimensions(parts,details):
    f=np.vstack([parts[n].vertices for n in ['LeftRim','RightRim','Bridge']]);ls=sorted([parts['LeftLens'].vertices,parts['RightLens'].vertices],key=lambda v:v[:,0].mean());return {'front_width_mm':float(np.ptp(f[:,0])),'lens_width_mm':[float(np.ptp(v[:,0])) for v in ls],'lens_height_mm':[float(np.ptp(v[:,1])) for v in ls],'inter_lens_gap_mm':float(ls[1][:,0].min()-ls[0][:,0].max()),'temple_centerline_arc_mm':{n:x['arc_length_mm'] for n,x in details.items()}}
