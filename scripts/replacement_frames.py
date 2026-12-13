"""Generate review-only parametric alternatives from scalar dimensions, never source meshes."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import trimesh as tm
from shapely.geometry import Polygon
from scripts.audit_templates import ROOT,T,validate_format,digest
from backend.exporter.final_validation import validate_bytes,validate_intersections
from backend.deformer.interface_geometry import temple_centerline,arc_length

OUT=ROOT/'output/internal-review/mount-review'
# superellipse power, primary colour, minimum outer wall on temple side
STYLES={
 'acetate_black':(3.5,'272427',4),'browline_metal':(2.6,'545562',3),
 'clubmaster_brown':(2.9,'76432C',4),'plastic_tortoise':(3.4,'9A5834',4),
 'rimless_titanium':(2.5,'89939B',4),'round_wire_metal':(2,'B49365',2),
 'rectangle_metal':(4,'6A6769',2.5),'rectangle_plastic':(4.2,'2A4056',4),
 'slim_rectangle_steel':(5,'A0A9B8',2.5),'cat_eye_gold':(2.6,'CF9E49',4),
 'oversized_clear':(2.15,'B5CDD8',4),'geometric_metal':(2,'505F71',3)}
def solid(poly,z0,z1):
    assert poly.is_valid
    m=tm.creation.extrude_polygon(poly,z1-z0,engine='earcut')
    m.apply_translation([0,0,z0])
    return m
def box(x,y,z,w,h,d):
    return tm.creation.box([w,h,d]).apply_translation([x,y,z])
def binding(name,m,depth):
    return dict(part=name,vertices=np.where(abs(m.vertices[:,2]-depth)<1e-6)[0].tolist())
def arm(x,start,length,angle,width):
    # Each ring is a section perpendicular to the depth axis.
    n=48
    u=np.linspace(0,1,n+1)
    theta=np.deg2rad(angle)*np.clip((u[1:]-.68)/.13,0,1)
    z=start-np.r_[0,np.cumsum(np.cos(theta))]*length/n
    y=-np.r_[0,np.cumsum(np.sin(theta))]*length/n
    vs=[];fs=[]
    for i,t in enumerate(u):
        h=1.35+.65*np.cos(t*np.pi)**2
        for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]:
            vs.append([x+a*width/2,y[i]+b*h,z[i]])
        if i:
            for j in range(4):
                a=4*(i-1)+j;b=4*(i-1)+(j+1)%4
                fs.extend([[a,b,b+4],[a,b+4,a+4]])
    fs.extend([[0,2,1],[0,3,2],[4*n,4*n+1,4*n+2],[4*n,4*n+2,4*n+3]])
    m=tm.Trimesh(vs,fs,process=False)
    m.fix_normals()
    return m
def fit_mounts(scene):
    """Millimetre-space static mounting geometry. Preserve the authored arm curve."""
    meshes=scene.geometry
    anchors={'NoseBridge':meshes['Bridge'].bounds.mean(0)}
    for side in ('Left','Right'):
        hinge=meshes[side+'Hinge']
        arm_mesh=meshes[side+'Temple']
        front=meshes.get(side+'Rim',meshes.get('Frame'))
        face_z=front.bounds[0,2]
        arm_z=arm_mesh.bounds[1,2]
        if face_z-arm_z<1:raise ValueError('Insufficient hinge depth')
        # Keep a small non-intersecting clearance on both ends of the connector.
        z=hinge.vertices[:,2]
        hinge.vertices[:,2]=np.where(z>z.mean(),face_z-.01,arm_z+.01)
        center=hinge.bounds.mean(0)
        root=arm_mesh.vertices[np.isclose(arm_mesh.vertices[:,2],arm_z)].mean(0)
        arm_mesh.apply_translation([*(center[:2]-root[:2]),0])
        anchors[side+'Hinge']=center
        anchors[side+'TempleRoot']=arm_mesh.vertices[np.isclose(arm_mesh.vertices[:,2],arm_z)].mean(0)
        anchors[side+'LensCenter']=meshes[side+'Lens'].bounds.mean(0)
    scene.metadata.update(anchors={k:(v*.001).tolist() for k,v in anchors.items()},
                          anchor_units='m',vto_approved=False,production_approved=False)

def verify_mounts(scene):
    """Check attachment faces, anchor registration and handedness after GLB reload in mm."""
    metadata=scene.metadata
    if metadata.get('anchor_units')!='m' or metadata.get('vto_approved') is not False:
        raise ValueError('Unverified anchor metadata')
    m=scene.geometry
    out={}
    for side,sign in [('Left',1),('Right',-1)]:
        h=m[side+'Hinge']
        arm_mesh=m[side+'Temple']
        root=arm_mesh.vertices[np.isclose(arm_mesh.vertices[:,2],arm_mesh.bounds[1,2])].mean(0)
        pivot=h.bounds.mean(0)
        if pivot[0]*sign<=0:raise ValueError('Wrong hinge side')
        for label,point in [('Hinge',pivot),('TempleRoot',root)]:
            a=np.asarray(metadata['anchors'][side+label])*1000
            if a.shape!=(3,) or not np.isfinite(a).all() or np.linalg.norm(a-point)>.001:
                raise ValueError('Stale attachment anchor')
        gap=np.linalg.norm(root-[pivot[0],pivot[1],h.bounds[0,2]])
        if not .009<gap<.011:raise ValueError('Temple socket mismatch')
        # Verify frame contact on the same side, including rimless mounting tabs.
        cm=tm.collision.CollisionManager()
        cm.add_object('base',m.get(side+'Rim',m.get('Frame')))
        distance=cm.min_distance_single(h)
        if not .009<distance<.011:raise ValueError('Frame socket mismatch')
        out[side]=dict(root_mm=root.tolist(),pivot_mm=pivot.tolist(),
                       root_gap_mm=float(gap),frame_gap_mm=float(distance))
    out['hinge_spacing_mm']=float(np.linalg.norm(np.subtract(out['Left']['pivot_mm'],out['Right']['pivot_mm'])))
    return out

def build(name,d):
    exponent,color,wall=STYLES[name]
    w,h,b=d.lens_width,d.lens_height,d.bridge_width
    if d.frame_width+1e-6 < 2*(w+wall)+b:
        raise ValueError('Front too narrow for the lenses, bridge and required wall')
    rimless=name=='rimless_titanium'
    brow=name in ('browline_metal','clubmaster_brown')
    scene=tm.Scene(metadata={'vto_approved':False,'production_approved':False,'units':'m','candidate':name})
    rules={};pairs=[]
    def add(key,m,hexcolor=color,alpha=255):
        assert m.is_volume and m.is_watertight,key
        m.visual=tm.visual.TextureVisuals(material=tm.visual.material.PBRMaterial(
            name=key,baseColorFactor=[*bytes.fromhex(hexcolor),alpha],
            metallicFactor=.65 if alpha==255 and wall<4 else .06,roughnessFactor=.28,
            alphaMode='BLEND' if alpha<255 else 'OPAQUE'))
        scene.add_geometry(m,geom_name=key,node_name=key)
    a=np.arange(96)*np.pi/48
    x,y=[np.sign(v)*abs(v)**(2/exponent) for v in [np.cos(a),np.sin(a)]]
    if name=='geometric_metal':
        x=np.array([-1,-.62,.62,1,1,.62,-.62,-1])
        y=np.array([-.54,-1,-1,-.54,.54,1,1,.54])
    if name=='cat_eye_gold':
        y=y+.34*np.maximum(x,0)**2
        y=2*(y-y.min())/np.ptp(y)-1
    c=(b+w)/2
    # bridge and pad supports are separated from the retaining lip by 0.04 mm
    bz=.43 if rimless else 1.04
    add('Bridge',box(0,0,bz+.8,b,2.7,1.6))
    if rimless:
        # The measured front includes both mounting tabs.
        tabs=[]
    for sign,side in [(1,'Left'),(-1,'Right')]:
        def outline(xx,yy):return list(zip(sign*xx,yy))
        lp=Polygon(outline(c+x*w/2,y*h/2))
        lens=solid(lp,-1.65,-1.05)
        add(side+'Lens',lens,'739EB6',68)
        hinge_x=sign*(d.frame_width/2-.82)
        if rimless:
            extra=d.frame_width/2-(b/2+w)
            tabs.append(box(sign*(d.frame_width/2-(extra+2)/2),0,-.31,extra+2,4,1.4))
            tabs.append(box(sign*(b/2+.65),0,-.31,3,3.5,1.4))
            base='Frame'
            z=-1.05
            pairs.append(('Frame',side+'Lens'))
        else:
            thick=max(d.rim_thickness,2.6 if 'plastic' in name or 'acetate' in name else 1)
            oy=y*(h/2+thick+(2.8 if brow else 0)*np.clip(y,0,1))
            ox=c+x*(w/2+thick)+(d.frame_width/2-c-w/2-thick)*np.maximum(x,0)**5
            outer=outline(ox,oy)
            inner=outline(c+x*(w/2-.45),y*(h/2-.45))
            rim=solid(Polygon(outer,[inner]),-1,1)
            base=side+'Rim'
            add(base,rim,color,145 if name=='oversized_clear' else 255)
            pairs.extend([(base,side+'Lens'),(base,'Bridge')])
            z=-1.04
        hinge=box(hinge_x,0,z-1,1.5,3.6,2)
        add(side+'Hinge',hinge,'A39883')
        start=z-2.04
        temple=arm(hinge_x,start,d.temple_length,d.temple_curve_angle,1.5)
        add(side+'Temple',temple)
        pairs.extend([(base,side+'Hinge'),(side+'Hinge',side+'Temple')])
        if not rimless:
            seat=[int(np.argmin(np.linalg.norm(rim.vertices[:,:2]-v,axis=1))) for v in outer]
            rules[side]=dict(frame_hinge=binding(side+'Hinge',hinge,z-2),
                temple_root=binding(side+'Temple',temple,start),
                temple_sections=[dict(part=side+'Temple',vertices=list(range(i,i+4))) for i in range(0,len(temple.vertices),4)],
                lens_seat=dict(part=base,vertices=seat))
        # Adjustable pads are illustrative and not fitted to a user.
        px=sign*(b/2-3.25)
        add(side+'PadArm',box(px,0,(-5+bz-.04)/2,.68,.8,bz-.04+5),'968679')
        pad=tm.creation.icosphere(subdivisions=3,radius=1)
        pad.vertices*=np.array([1.5,4.4,2])
        pad.apply_translation([px,0,-7.04])
        add(side+'NosePad',pad,'BCCDD7',140)
        pairs.extend([('Bridge',side+'PadArm'),(side+'PadArm',side+'NosePad')])
    if rimless:
        add('Frame',tm.util.concatenate(tabs))
        pairs.append(('Frame','Bridge'))
    fit_mounts(scene)
    for m in scene.geometry.values():m.apply_scale(.001)
    return scene,rules,pairs

def validate(path,scene,d,rules,pairs):
    fmt=validate_format(path)
    if fmt['errors'] or fmt['warnings']:raise ValueError(fmt)
    actual=validate_bytes(path.read_bytes(),scene,d,rules or None)
    s=tm.load_scene(path,process=False)
    if not rules:validate_intersections(s)
    for m in s.geometry.values():m.apply_scale(1000)
    mounts=verify_mounts(s)
    gaps={}
    for a,b in pairs:
        cm=tm.collision.CollisionManager()
        cm.add_object(a,s.geometry[a])
        gaps[a+' / '+b]=float(cm.min_distance_single(s.geometry[b]))
    for side in ('Left','Right'):
        length=arc_length(temple_centerline(s.geometry[side+'Temple'],96))
        if abs(length-d.temple_length)>.25: raise ValueError(length)
        actual[side.lower()+'_section_length_mm']=length
    if max(gaps.values())>.12:raise ValueError({k:v for k,v in gaps.items() if v>.12})
    return dict(mounts=mounts,format=fmt,measurements=actual,clearances_mm=gaps)
def generate(name):
    source=T/(name+'.json')
    native=json.loads(source.read_text())['dimensions']
    d=SimpleNamespace(**native)
    d.frame_width=max(d.frame_width,2*(d.lens_width+STYLES[name][2])+d.bridge_width)
    scene,rules,pairs=build(name,d)
    path=OUT/(name+'.glb')
    path.write_bytes(scene.export(file_type='glb'))
    report=validate(path,scene,d,rules,pairs)
    return dict(**report,source_metadata_sha256=digest(source),glb_sha256=digest(path),
        original_width_mm=native['frame_width'],target_width_mm=d.frame_width,
        checks_passed=True,production_approved=False)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    records={}
    for name in STYLES:
        try:records[name]=generate(name)
        except Exception as exc:records[name]=dict(checks_passed=False,error=repr(exc),production_approved=False)
        print(name,records[name].get('error','OK'),flush=True)
    (OUT/'results.json').write_text(json.dumps(records,indent=2,allow_nan=False))
    if not all(r['checks_passed'] for r in records.values()):raise SystemExit(1)
