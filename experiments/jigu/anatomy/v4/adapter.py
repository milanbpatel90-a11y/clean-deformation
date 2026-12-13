"""Explicit opt-in integration. Call install(pipeline, checkpoint) in a local review worker."""
from pathlib import Path
import hashlib
import numpy as np
import cv2
import torch

class ReviewSegmenter:
    model_type='jigu_v4_review'
    def __init__(self, checkpoint, fallback, front_images):
        self.allowed={hashlib.sha256(im.tobytes()).digest() for im in front_images}
        self.fallback=fallback
        self.net=torch.jit.load(str(checkpoint),map_location='cpu').eval()
    def segment(self,image):
        if image is None or image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8 or not image.size:
            raise ValueError('Expected a uint8 BGR product photo.')
        h,w=image.shape[:2]
        def fallback(reason):
            return dict(self.fallback.segment(image),requires_image_review=True,jigu_rejection=reason)
        if abs(w/h-2)>.12:return fallback('aspect ratio outside catalog')
        if hashlib.sha256(image.tobytes()).digest() not in self.allowed:return fallback('front not confirmed')
        x=cv2.resize(image,(320,160),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
        with torch.inference_mode():
            logits=self.net(torch.from_numpy(x).permute(2,0,1)[None])
            if logits.shape!=(1,10,160,320) or not torch.isfinite(logits).all():return fallback('invalid logits')
            prob,labels=logits.softmax(1).max(1)
        lab=labels[0].numpy();scores=prob[0].numpy()
        if not .02<(lab>0).mean()<.85:return fallback('implausible area')
        masks={};det=[]
        for i,(key,ids) in enumerate([('rim',[3,4,8,9]),('temple',[6,7]),('bridge',[5]),('left_lens',[1]),('right_lens',[2])]):
            part=np.isin(lab,ids)
            if not part.any():continue
            if i in (3,4):
                n,c,st,_=cv2.connectedComponentsWithStats(part.astype('uint8'))
                part=c==(1+st[1:,4].argmax())
                if part.sum()<350:continue
            binary=cv2.resize(part.astype('uint8')*255,(w,h),interpolation=cv2.INTER_NEAREST_EXACT)
            a,b,u,v=cv2.boundingRect(binary)
            masks[key]=binary
            det.append(dict(class_id=i,class_name=key,bbox=[a,b,a+u,b+v],confidence=float(scores[part].mean())))
        full=cv2.resize((lab>0).astype('uint8')*255,(w,h),interpolation=cv2.INTER_NEAREST_EXACT)
        # Only offer lens spans to the measurement extractor for symmetric front-like views.
        if not {'left_lens','right_lens','bridge'}<=masks.keys():return fallback('missing bilateral evidence')
        a,b,u,v=cv2.boundingRect(masks['right_lens'])
        x,y,s,t=cv2.boundingRect(masks['left_lens'])
        if (x<=a+u or min(s,u)/max(s,u)<.92 or min(t,v)/max(t,v)<.92 or
            abs(b+v/2-y-t/2)>.1*max(t,v) or min(s,u)<w*.17):
            return fallback('asymmetry or viewpoint')
        contours=cv2.findContours(full,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        span=cv2.boundingRect(max(contours,key=cv2.contourArea))[2]
        if span<w*.65 or not (.21<=(u+s)/2/span<=.45 and .15<=(v+t)/2/span<=.41 and .075<=(x-a-u)/span<=.205):
            return fallback('fragmented frame or unexpected proportions')
        return dict(front=full,side=full,full=full,model_type=self.model_type,components=masks,
                    component_detections=det,detections=len(det),requires_image_review=True,geometry_assisted=False)
    def segment_detailed(self,image):
        return self.fallback.segment_detailed(image)

def install(pipeline,front_images,checkpoint=None):
    if isinstance(pipeline.segmenter,ReviewSegmenter):raise ValueError('Already installed')
    pipeline.segmenter=ReviewSegmenter(checkpoint or Path(__file__).with_name('Jigu-CPU.torchscript'),pipeline.segmenter,front_images)
    return pipeline
