"""Per-image evidence. Reject ambiguous backgrounds, views and physical scales."""
import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def studio_foreground(image):
    h,w=image.shape[:2]
    border=np.concatenate([image[0],image[-1],image[:,0],image[:,-1]])
    bg=np.median(border.astype(float),axis=0)
    if bg.min()<190 or np.quantile(np.max(abs(border-bg),axis=1),.95)>12:
        return None
    distance=np.max(abs(image.astype(float)-bg),axis=2)
    ink=np.uint8(distance>20)
    count,labels,stats,_=cv2.connectedComponentsWithStats(ink)
    keep=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=max(8,h*w*.00008)]
    mask=np.uint8(np.isin(labels,keep))*255
    if not mask.any():
        return None
    x,y,bw,bh=cv2.boundingRect(mask)
    if min(x,y,w-x-bw,h-y-bh)<1 or bw/w<.25:
        return None
    return mask


def full_silhouette(image,lenses=None):
    mask=studio_foreground(image)
    if mask is None:
        return None
    for glass in (lenses or {}).values():
        mask=cv2.bitwise_or(mask,np.asarray(glass,dtype=np.uint8))
    return mask


def temple_trace(mask, hinge_xy, mm_per_pixel=None,profile_confirmed=False,frame_mask=None,view="side"):
    """Trace a single segmented arm; a confirmed hinge chooses the physical start."""
    if mask is not None and hinge_xy is None and frame_mask is not None and frame_mask.any():
        separation=cv2.distanceTransform(np.uint8(frame_mask==0),cv2.DIST_L2,5)
        y,x=np.nonzero((mask!=0)&(separation<=2))
        if len(x) and np.ptp(x)<.1*cv2.boundingRect(mask)[2]:
            hinge_xy=(float(np.median(x)),float(np.median(y)))
    if mask is None or hinge_xy is None or not profile_confirmed or view not in ("side","top"):
        raise ValueError("Confirm the side view, isolated temple mask and hinge before measuring")
    binary=np.uint8(mask!=0)
    if cv2.connectedComponents(binary)[0]!=2:
        raise ValueError("Temple mask must contain one connected arm")
    # Distance-weighted geodesic favors the medial ridge over boundary shortcuts.
    ridge=cv2.distanceTransform(binary,cv2.DIST_L2,5)
    ys,xs=np.nonzero(binary)
    idx=np.full(binary.shape,-1,int);idx[ys,xs]=np.arange(len(xs))
    if len(xs)<8:
        raise ValueError("Temple mask is too short")
    start=int(np.argmin((xs-hinge_xy[0])**2+(ys-hinge_xy[1])**2))
    if np.hypot(xs[start]-hinge_xy[0],ys[start]-hinge_xy[1])>max(3,.02*np.ptp(xs)):
        raise ValueError("Hinge landmark is outside the temple mask")
    rows=[];cols=[];weights=[]
    for dy,dx in ((1,0),(0,1),(1,1),(1,-1)):
        yy=ys+dy;xx=xs+dx
        inside=(xx>=0)&(xx<binary.shape[1])&(yy>=0)&(yy<binary.shape[0])
        a=np.flatnonzero(inside);b=idx[yy[a],xx[a]];valid=b>=0;a,b=a[valid],b[valid]
        rows.extend(a);cols.extend(b)
        weights.extend(np.hypot(dx,dy)*(1+1/np.maximum(1,ridge[ys[a],xs[a]])))
    graph=coo_matrix((weights,(rows,cols)),shape=(len(xs),len(xs))).tocsr()
    dist,parents=dijkstra(graph,directed=False,indices=start,return_predecessors=True)
    end=int(np.argmax(dist))
    path=[end]
    while path[-1]!=start:
        path.append(int(parents[path[-1]]))
    points=np.c_[xs[path[::-1]],ys[path[::-1]]].astype(np.float32)
    curve=cv2.approxPolyDP(points,max(1.,np.ptp(xs)*.003),False).reshape(-1,2)
    length=float(np.linalg.norm(np.diff(curve,axis=0),axis=1).sum())
    if mm_per_pixel is not None and (not np.isfinite(mm_per_pixel) or mm_per_pixel<=0):
        raise ValueError("Invalid side-view physical scale")
    vectors=np.diff(curve,axis=0)
    directions=np.unwrap(np.arctan2(vectors[:,1],vectors[:,0]))
    cumulative=np.r_[0.,np.cumsum(np.linalg.norm(vectors,axis=1))]
    # Estimate the main bend from sustained changes of heading. Tip bevels
    # and small pixel-scale steps should not define an ear-bend landmark.
    def at(distance):
        return np.array([np.interp(distance,cumulative,curve[:,axis]) for axis in (0,1)])
    bends=[]
    for t in np.linspace(.25,.84,45)*length:
        a,b,c=at(t-.12*length),at(t),at(t+.12*length)
        u,v=b-a,c-b
        bends.append((abs(np.arctan2(u[0]*v[1]-u[1]*v[0],u@v)),b))
    angle,bend=max(bends,key=lambda sample:sample[0])
    return dict(hinge=curve[0].tolist(),tip=curve[-1].tolist(),centerline=curve.tolist(),
        apparent_ear_bend_xy=bend.tolist() if angle>np.deg2rad(8) and view=="side" else None,
        projected_wrap_degrees=float(np.rad2deg(directions[-1]-directions[0])) if view=="top" else None,
        apparent_length_px=length,projected_length_mm=length*mm_per_pixel if mm_per_pixel else None,
        physical_temple_length_mm=None,source="side-plane projection; out-of-plane curvature unmeasured")


def appearance(image,masks):
    result={}
    for name,mask in masks.items():
        pixels=image[mask!=0]
        if len(pixels)<15:
            continue
        light=pixels.mean(axis=1)
        sample=pixels[(light>=np.quantile(light,.15))&(light<=np.quantile(light,.7))]
        if len(sample):
            rgb=np.median(sample,axis=0).astype(int)[::-1]
            result[name]="#"+"".join(f"{v:02x}" for v in rgb)
    return result
