"""Original procedural full-rim review geometry. Dimensions and optical loops are explicit inputs."""
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d

from backend.deformer.interface_geometry import fit_temple_length

TAU=2*np.pi


def surface(rings,closed=False):
    rings=np.asarray(rings)
    count,columns=rings.shape[:2]
    vertices=list(rings.reshape(-1,3));faces=[]
    for i in range(count if closed else count-1):
        j=(i+1)%count
        for k in range(columns):
            n=(k+1)%columns
            a,b,c,d=i*columns+k,i*columns+n,j*columns+n,j*columns+k
            faces.extend(((a,b,c),(a,c,d)))
    if not closed:
        for i in (0,count-1):
            center=len(vertices);vertices.append(rings[i].mean(0))
            for k in range(columns):
                faces.append((i*columns+k,center,i*columns+(k+1)%columns))
    mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    mesh.fix_normals()
    return mesh


def optical_loop(mask,blend,samples=64):
    import cv2
    if mask is None or mask.ndim != 2:
        raise ValueError("Expected one optical aperture mask")
    mask=np.uint8(mask!=0)
    if cv2.connectedComponents(mask)[0]!=2:
        raise ValueError("Optical aperture must be one connected region")
    rings,hierarchy=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(rings)!=1:
        raise ValueError("Optical aperture cannot contain holes")
    hull=cv2.contourArea(cv2.convexHull(rings[0]))
    if hull<25 or cv2.contourArea(rings[0])/hull<.90:
        raise ValueError("Unsupported concave or unresolved optical aperture")
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours: raise ValueError("Missing optical aperture")
    # Convex optical blanks on this wire family can be partially obscured by
    # the folded temple. Interpolate missing edge spans along the convex hull.
    boundary=cv2.convexHull(max(contours,key=cv2.contourArea)).reshape(-1,2).astype(float)
    edges=np.roll(boundary,-1,axis=0)-boundary
    xy=np.vstack([v+np.linspace(0,1,max(2,int(np.linalg.norm(e))),endpoint=False)[:,None]*e
                  for v,e in zip(boundary,edges)])
    xy[:,1]*=-1
    xy=(xy-(xy.min(0)+xy.max(0))/2)/np.ptp(xy,axis=0)*2
    angles=np.arctan2(xy[:,1],xy[:,0]);order=np.argsort(angles)
    a=np.arange(samples)*TAU/samples
    radius=np.interp(a,angles[order],np.linalg.norm(xy,axis=1)[order],period=TAU)
    radius=gaussian_filter1d(radius,1.2,mode="wrap")
    loop=np.c_[np.cos(a),np.sin(a)]*(1+blend*(radius-1))[:,None]
    return (loop-(loop.max(0)+loop.min(0))/2)/np.ptp(loop,axis=0)


def bindings(first,other,side_sign=None):
    indices=np.arange(len(first.vertices))
    if side_sign is not None:
        indices=indices[first.vertices[indices,0]*side_sign>0]
    points,dist,faces=trimesh.proximity.closest_point_naive(other,first.vertices[indices])
    i=int(dist.argmin());face=other.faces[faces[i]]
    weights=trimesh.triangles.points_to_barycentric(other.vertices[face][None],points[i:i+1])[0]
    return dict(vertices=[int(indices[i])],weights=[1.]),dict(vertices=face.tolist(),weights=weights.tolist())


def build(target,masks,blend=1.,bend=12.,color="#ae8582"):
    if target.material!="metal" or target.shape!="geometric" or not (0<=blend<=1 and 8<=bend<=20):
        raise ValueError("Unsupported wire family, material or contour controls")
    limits={"frame_width":(132,138),"lens_width":(48,52),"lens_height":(43,47),
            "bridge_width":(16,20),"temple_length":(135,145)}
    if any(not lo<=getattr(target,key)<=hi for key,(lo,hi) in limits.items()):
        raise ValueError("Outside the wire-frame internal investigation range")
    if not .95<=target.rim_thickness<=1.6:
        raise ValueError("Unsupported wire rim thickness")
    return _assemble(target,masks,blend,bend,color)


def _assemble(target,masks,blend,bend,color,*,solid=False,hinge_fraction=None,bridge_fraction=None):
    scene=trimesh.Scene()
    parts={};anchors={};ends={};theta=np.arange(12)*TAU/12
    def add(name,mesh,material_color=None,lens=False):
        if material_color is None: material_color=color
        mat=trimesh.visual.material.PBRMaterial(name=name,baseColorFactor=material_color,
             metallicFactor=0 if lens or solid else .7,roughnessFactor=.12 if lens else .33,alphaMode="BLEND" if lens else "OPAQUE")
        mesh.visual=trimesh.visual.TextureVisuals(material=mat)
        parts[name]=mesh
        scene.add_geometry(mesh,geom_name=name,node_name=name)
    color=[*bytes.fromhex(color.lstrip("#")),255]
    lens_rgb=list(bytes.fromhex(target.lens_color.lstrip("#"))) if target.lens_color else [216,225,227]
    opacity=target.lens_opacity if target.lens_opacity is not None else 58/255
    if len(lens_rgb)!=3 or not 0<=opacity<=1:
        raise ValueError("Invalid lens tint or opacity")
    optical_targets={}
    for side,sign in (("Left",-1),("Right",1)):
        loop=optical_loop(masks[side.lower()+"_lens"],blend)*[target.lens_width,target.lens_height]
        center=np.array([sign*(target.lens_width+target.bridge_width)/2,0.])
        norm=loop/np.linalg.norm(loop,axis=1)[:,None]
        def ring(delta,z):
            return np.c_[center+loop+delta*norm,np.full(len(loop),z)]
        glass=surface([ring(0,-.25),ring(0,.25)])
        add(side+"Lens",glass,[*lens_rgb,round(opacity*255)],True)
        optical_targets[side]=(center+loop).tolist()
        # Eight profile corners form a U-shaped physical lens groove.
        outer=ring(target.rim_thickness-.10,-.7)
        idx=int(np.argmax(sign*outer[:,0]))
        if hinge_fraction is not None:
            # Place the endpiece near the observed hinge height on the outer arc.
            score=sign*loop[:,0]-.12*(loop[:,1]-hinge_fraction*target.lens_height)**2
            idx=int(np.argmax(score))
        extra=target.frame_width/2-sign*outer[idx,0]
        if not 0<=extra<=12: raise ValueError("Unsupported wire-frame endpiece width")
        distance=np.minimum(abs(np.arange(len(loop))-idx),len(loop)-abs(np.arange(len(loop))-idx))
        lug=np.maximum(0,1-distance/6)**2
        if hinge_fraction is not None:
            outer[:,0]+=lug*(sign*target.frame_width/2-outer[:,0])
        else:
            outer[:,0]+=sign*extra*lug
        top=outer.copy();top[:,2]=.7
        rings=[ring(-.32,-.7),outer,top,ring(-.32,.7),ring(-.32,.29),ring(.08,.29),ring(.08,-.29),ring(-.32,-.29)]
        add(side+"Rim",surface(rings,closed=True))
        inner=int(np.argmin(sign*loop[:,0]))
        ends[side]=[sign*target.bridge_width/2,loop[inner,1],1.]
        if bridge_fraction is not None:
            # Find the closest available mount at the measured bridge span.
            nasal=sign*target.bridge_width/2
            candidates=[loop[inner,1]]
            for i in range(len(outer)):
                start,end=outer[i-1],outer[i]
                if (start[0]-nasal)*(end[0]-nasal)<0:
                    t=(nasal-start[0])/(end[0]-start[0])
                    candidates.append(start[1]+t*(end[1]-start[1]))
            ends[side][1]=min(candidates,key=lambda y:abs(y-(bridge_fraction*target.lens_height-3)))
        x,y=outer[idx,:2];x-=sign*.4
        hinge=trimesh.creation.box([1.0,1.3,1.8])
        hinge.apply_translation([x,y,-1.35])
        add(side+"Hinge",hinge)
        depths=np.linspace(-.85,-target.temple_length,42)
        shaft=[]
        rx,ry=(1.25,2.1) if solid else (.56,.85)
        for z in depths:
            u=-z/target.temple_length
            cy=y-bend*(np.clip((u-.68)/.32,0,1)**1.4)
            cx=x+sign*2.*np.sin(np.pi*u)
            shaft.append(np.c_[cx+rx*np.cos(theta),cy+ry*np.sin(theta),np.full(len(theta),z)])
        arm=surface(shaft)
        fit_temple_length(arm,target.temple_length,hinge.bounds.mean(0))
        add(side+"Temple",arm)
        anchors[side+"Hinge"]=hinge.bounds.mean(0).tolist()
        anchors[side+"LensCenter"]=[*center,0.]
    bridge=[]
    for u in np.linspace(0,1,24):
        x,y,z=np.array(ends["Left"])*(1-u)+np.array(ends["Right"])*u
        bridge.append(np.c_[np.full(len(theta),x),y+3*np.sin(np.pi*u)+(1.5 if solid else .42)*np.cos(theta),z+.28*np.sin(theta)])
    add("Bridge",surface(bridge))
    anchors["NoseBridge"]=parts["Bridge"].bounds.mean(0).tolist()
    interfaces={}
    for side,sign in (("Left",-1),("Right",1)):
        contact={}
        for key,na,nb in (("rim",side+"Rim",side+"Hinge"),("arm",side+"Temple",side+"Hinge"),
                          ("bridge","Bridge",side+"Rim")):
            # Bind receiving surfaces to the nearest actual hardware vertex.
            if key=="bridge":
                aa,bb=bindings(parts[na],parts[nb],sign)
                contact["bridge"]=dict(part=na,**aa);contact["bridge_rim"]=dict(part=nb,**bb)
            else:
                bb,aa=bindings(parts[nb],parts[na])
                contact[key]=dict(part=na,**aa);contact[key+"_hardware"]=dict(part=nb,**bb)
        interfaces[side]=dict(method="machined_groove_v1",contact=contact)
    scene.metadata.update(requested_optical_loops_mm=optical_targets,landmarks_mm=anchors,interfaces=interfaces,review_only=True,vto_approved=False,commercially_approved=False)
    return scene
