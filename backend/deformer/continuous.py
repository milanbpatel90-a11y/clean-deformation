"""Bounded radial cage in the XY lens plane, and localized posterior temple bend."""
import numpy as np
import trimesh
from shapely.geometry import LineString, Point, Polygon

from backend.deformer.interface_geometry import projected_surface


def apply_contours(context, contours):
    """Contours are per-lens XY unit-box loops, Y up; preserve depth and shared seats."""
    for side in ("Left","Right"):
        points=getattr(contours,side.lower())
        if not points:
            continue
        xy=np.asarray(points,dtype=float)
        if xy.ndim!=2 or xy.shape[1]!=2 or not 8<=len(xy)<=512 or not np.isfinite(xy).all():
            raise ValueError("Contour requires 8–512 finite XY points")
        if xy.min()<0 or xy.max()>1 or np.any(np.ptp(xy,axis=0)<.9):
            raise ValueError("Contour must span its own normalized lens box")
        lens=context.mesh(side+"Lens")
        lo,hi=lens.bounds[:,:2]
        polygon=Polygon(lo+(xy-xy.min(0))/np.ptp(xy,axis=0)*(hi-lo))
        original=projected_surface(lens)
        center=(lo+hi)/2
        if not polygon.is_valid or not polygon.contains(Point(center)) or original.geom_type!="Polygon":
            raise ValueError("Contour must be a simple star-shaped lens loop")
        context.template_scene.metadata.setdefault("requested_optical_loops_mm",{})[side]=list(polygon.exterior.coords)
        angles=np.linspace(-np.pi,np.pi,129)
        scales=[]
        radii=[]
        for angle in angles:
            unit=np.array([np.cos(angle),np.sin(angle)])
            ray=LineString([center,center+unit*100])
            a,b=[ray.intersection(p.exterior) for p in (original,polygon)]
            if a.geom_type!="Point" or b.geom_type!="Point":
                raise ValueError("Contour crosses a radial cage spoke more than once")
            scales.append(b.distance(Point(center))/a.distance(Point(center)))
            radii.append(a.distance(Point(center)))
        if max(np.abs(np.array(scales)-1))>.18:
            raise ValueError("Contour exceeds the calibrated family envelope")
        relief=None
        if max(np.abs(np.array(scales)-1))>.025:
            rim_points=context.mesh(side+"Rim").vertices
            closest,distances,_=trimesh.proximity.closest_point_naive(lens,rim_points)
            direction=(rim_points-closest)/np.maximum(distances[:,None],1e-9)
            relief=.052*np.clip((.15-distances)/.075,0,1)[:,None]*direction
        for part in ("Lens","Rim"):
            mesh=context.mesh(side+part)
            v=mesh.vertices.copy()
            delta=v[:,:2]-center
            theta=np.arctan2(delta[:,1],delta[:,0])
            distance=np.linalg.norm(delta,axis=1)-np.interp(theta,angles,radii)
            # Carry the complete groove with the optical boundary. Blend out before
            # the hinge and bridge lugs, which belong to the structural front.
            weight=np.clip((4.-distance)/3.,0.,1.)
            weight=weight*weight*(3.-2.*weight)
            scale=1+(np.interp(theta,angles,scales)-1)*weight
            v[:,:2]=center+delta*scale[:,None]
            if part=="Rim" and relief is not None:
                v+=relief
            mesh.vertices=v


def ear_bend(mesh,degrees):
    if abs(degrees)>3:
        raise ValueError("Ear-bend adjustment exceeds 3 degrees")
    v=mesh.vertices.copy()
    z=mesh.bounds[0,2]+35
    pivot=v[np.argmin(abs(v[:,2]-z))].copy()
    pivot[2]=z
    angle=np.deg2rad(degrees)*np.clip((z-v[:,2])/8,0,1)
    y,depth=(v-pivot)[:,1:].T
    v[:,1]=pivot[1]+np.cos(angle)*y-np.sin(angle)*depth
    v[:,2]=z+np.sin(angle)*y+np.cos(angle)*depth
    mesh.vertices=v


def brow_section(rim, x):
    """Return the Y extents of the upper solid intersecting a vertical XY cut."""
    segment=projected_surface(rim).intersection(LineString([(x,-200),(x,200)]))
    lines=list(getattr(segment,"geoms",[segment]))
    lines=[line for line in lines if line.geom_type=="LineString" and line.length>.05]
    if len(lines)<2:
        raise ValueError("Brow wall and lower rim could not be independently measured")
    return max((line.bounds[1],line.bounds[3]) for line in lines)


def adjust_brow_wall(context,delta):
    if abs(delta)>.16:
        raise ValueError("Brow wall adjustment exceeds 0.16 mm")
    targets={}
    for side in ("Left","Right"):
        rim=context.mesh(side+"Rim")
        lens=context.mesh(side+"Lens")
        x=lens.bounds[:,0].mean()
        inner,outer=brow_section(rim,x)
        # Preserve the machined seat and attachment lugs; vary the outer brow.
        v=rim.vertices.copy()
        wy=np.clip((v[:,1]-inner-1.)/max(.1,outer-inner-1.),0,1)
        wx=np.clip(1-(abs(v[:,0]-x)/(lens.extents[0]*.42))**2,0,1)
        v[:,1]+=delta*wy*wx
        rim.vertices=v
        targets[side]=[float(x),float(outer-inner+delta)]
    return targets
