"""Weak-perspective registration and raster metrics. Geometry is in millimetres."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

VIEWS={"front":(0,0),"left_side":(-90,0),"right_side":(90,0),"top":(0,85),
       "left_quarter":(-35,8),"right_quarter":(35,8)}


@dataclass
class Camera:
    pose: np.ndarray
    shape: tuple
    calibration: str
    error_px: float | None = None

    def project(self,vertices):
        yaw,pitch,roll,scale,x,y=self.pose[:6]
        points=Rotation.from_euler("yxz",[yaw,pitch,roll],degrees=True).apply(vertices)
        if len(self.pose)==7:
            depth=self.pose[6]-points[:,2]
            if np.any(depth<=0):
                raise ValueError("Landmark behind fitted camera")
            points=points*(self.pose[6]/depth[:,None])
        return points[:,:2]*[scale,-scale]+[x,y]


def register(scene, mask, view, landmarks=None):
    if view not in VIEWS or mask.ndim!=2 or not mask.any():
        raise ValueError("A nonempty reference silhouette and named view are required")
    yaw,pitch=VIEWS[view]
    camera=Camera(np.array([yaw,pitch,0,1,0,0],float),mask.shape,"silhouette bounding box")
    pts=camera.project(np.vstack([m.vertices for m in scene.geometry.values()]))
    x,y,w,h=cv2.boundingRect(np.uint8(mask!=0))
    scale=float(np.median(np.array([w,h])/np.maximum(np.ptp(pts,axis=0),1e-6)))
    camera.pose[3:]=[scale,*(np.array([x+w/2,y+h/2])-scale*(pts.min(0)+pts.max(0))/2)]
    if landmarks:
        xyz,uv=map(np.asarray,zip(*landmarks))
        if len(xyz)<4 or np.linalg.matrix_rank(xyz-xyz.mean(0))<2:
            raise ValueError("Four non-collinear anatomical correspondences are required")
        def residual(pose):
            return (Camera(pose,mask.shape,"").project(xyz)-uv).ravel()
        bound=max(mask.shape)*3
        fit=least_squares(residual,camera.pose,bounds=([yaw-25,pitch-25,-20,scale*.5,-bound,-bound],
             [yaw+25,pitch+25,20,scale*2,bound,bound]),loss="soft_l1",f_scale=2)
        if len(xyz)>=6 and np.linalg.matrix_rank(xyz-xyz.mean(0))==3:
            radius=max(1.,float(np.linalg.norm(xyz,axis=1).max()))
            near=2.1*radius
            pinhole=least_squares(residual,[*fit.x,6*radius],bounds=(
                [yaw-25,pitch-25,-20,scale*.5,-bound,-bound,near],
                [yaw+25,pitch+25,20,scale*2,bound,bound,100*radius]),loss="soft_l1",f_scale=2)
            if np.linalg.norm(residual(pinhole.x)) < .85*np.linalg.norm(residual(fit.x)):
                fit=pinhole
        camera=Camera(fit.x,mask.shape,"anatomical landmarks (pinhole)" if len(fit.x)==7 else "anatomical landmarks",float(np.sqrt(np.mean(np.sum(residual(fit.x).reshape(-1,2)**2,axis=1)))))
    return camera


def project_mask(scene,camera,parts=None):
    mask=np.zeros(camera.shape,np.uint8)
    for name,mesh in scene.geometry.items():
        if parts is not None and name not in parts:
            continue
        vertices=np.rint(camera.project(mesh.vertices)).astype(np.int32)
        for tri in vertices[mesh.faces]:
            cv2.fillConvexPoly(mask,tri,255)
    return mask


def similarity(observed,projected):
    a,b=(np.uint8(m!=0) for m in (observed,projected))
    if a.shape!=b.shape or not a.any() or not b.any():
        raise ValueError("Both silhouettes must be observable in the same pixel coordinates")
    kernel=np.ones((3,3),np.uint8)
    ea,eb=[m-cv2.erode(m,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0) for m in (a,b)]
    da,db=[cv2.distanceTransform(1-e,cv2.DIST_L2,cv2.DIST_MASK_PRECISE) for e in (ea,eb)]
    distance=float((da[eb!=0].mean()+db[ea!=0].mean())/2)
    _,_,w,h=cv2.boundingRect(a)
    return dict(iou=float(np.sum(a&b)/np.sum(a|b)),boundary_distance_px=distance,
                normalized_contour_error=distance/np.hypot(w,h))


def temple_plane_arc(camera, pixels, lateral_mm):
    """Invert the camera on an assumed constant-X temple plane in millimetres."""
    yz=np.float32([[-30,0],[30,0],[30,-160],[-30,-160]])
    xyz=np.column_stack((np.full(4,lateral_mm),yz))
    image=camera.project(xyz).astype(np.float32)
    if cv2.contourArea(image)<10:
        raise ValueError("Temple plane is unobservable in this view")
    transform=cv2.getPerspectiveTransform(image,yz)
    pts=cv2.perspectiveTransform(np.float32(pixels).reshape(-1,1,2),transform).reshape(-1,2)
    return float(np.linalg.norm(np.diff(pts,axis=0),axis=1).sum())
