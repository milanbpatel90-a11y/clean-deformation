"""Find bilateral closed optical apertures in a near-frontal photograph."""
import cv2
import numpy as np


def propose_apertures(image):
    h,w=image.shape[:2]
    factor=min(1.,720/max(w,h))
    gray=cv2.cvtColor(cv2.resize(image,None,fx=factor,fy=factor),cv2.COLOR_BGR2GRAY)
    height,width=gray.shape
    edges=cv2.Canny(cv2.GaussianBlur(gray,(3,3),0),35,100)
    edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    candidates=[]
    for contour in contours:
        x,y,cw,ch=cv2.boundingRect(contour)
        area=cv2.contourArea(contour)
        if (.13*width<cw<.48*width and .12*height<ch<.8*height and
                .85<cw/ch<2.3 and .62<area/(cw*ch)<.95 and x>1 and y>1 and x+cw<width-1 and y+ch<height-1):
            candidates.append((x,y,cw,ch,area,contour))
    best=None
    for x,y,cw,ch,area,left in candidates:
        for xx,yy,ww,hh,area2,right in candidates:
            gap=xx-x-cw
            if not .04*cw<gap<.7*cw:
                continue
            similarity=min(cw,ww)/max(cw,ww)*min(ch,hh)/max(ch,hh)
            if similarity<.83 or abs(y+ch/2-yy-hh/2)>.10*ch:
                continue
            score=similarity*(area+area2)
            if best is None or score>best[0]:
                best=(score,left,right)
    if best is None:
        return {}
    result={}
    for name,contour in zip(("left_lens","right_lens"),best[1:]):
        mask=np.zeros((height,width),np.uint8)
        cv2.drawContours(mask,[contour],-1,255,-1)
        result[name]=cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)
    return result
