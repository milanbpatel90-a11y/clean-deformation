"""Opt-in review segmenter. Predictions are never physical measurements."""
import hashlib
from pathlib import Path
import cv2
import numpy as np
import torch

MODEL_SHA='d5ad4920fe90c8a6add1c7542c9715ccd6fb2fedc2c2443dcb7bf3b9a654bbd4'
NAMES='background left_lens right_lens left_rim right_rim bridge left_temple right_temple left_hinge right_hinge'.split()

def classify(logits):
    if logits.ndim!=4 or logits.shape[1]!=10 or not torch.isfinite(logits).all():
        raise ValueError('Invalid component scores')
    other,label=logits[:,:8].max(1)
    hinge,side=logits[:,8:].max(1)
    threshold=logits.new_tensor([.5,1.0])[side]
    return torch.where(hinge-other>threshold,8+side,label).byte()

class HingeReview:
    model_type='v4_hinge_review'
    def __init__(self,path):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=MODEL_SHA:
            raise ValueError('Unexpected weights for calibrated thresholds')
        self.net=torch.jit.load(str(path),map_location='cpu').eval()
        self.observations=[]

    @torch.inference_mode()
    def segment(self,image):
        rgb=cv2.resize(image,(320,160),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
        prediction=classify(self.net(torch.from_numpy(rgb).permute(2,0,1)[None]))[0].numpy()
        full=cv2.resize(prediction,image.shape[1::-1],interpolation=cv2.INTER_NEAREST_EXACT)
        components={name:cv2.inRange(full,k,k) for k,name in enumerate(NAMES) if k}
        centers={}
        for name in ['left_hinge','right_hinge']:
            count,_,stats,points=cv2.connectedComponentsWithStats(components[name])
            centers[name]=points[1+np.argmax(stats[1:,4])].tolist() if count>1 else None
        self.observations.append(centers)
        mask=cv2.inRange(full,1,9)
        return dict(front=mask,side=mask,full=mask,model_type=self.model_type,
                    components=components,component_detections=[],semantic_model_available=True)

    def get_hinge_observations(self) -> dict[str, tuple[float, float]] | None:
        """Return accumulated hinge centers with confidence validation.
        
        Returns validated hinge positions (confidence > 0.5 for acceptance) or None
        if insufficient observations or low confidence.
        """
        if not self.observations:
            return None
        
        # Aggregate observations by hinge side
        left_positions = []
        right_positions = []
        
        for obs in self.observations:
            if obs.get('left_hinge') is not None:
                left_positions.append(obs['left_hinge'])
            if obs.get('right_hinge') is not None:
                right_positions.append(obs['right_hinge'])
        
        # Require at least 50% detection rate across views for confidence > 0.5
        total_views = len(self.observations)
        result = {}
        
        if len(left_positions) >= max(1, total_views * 0.5):
            left_array = np.array(left_positions)
            result['left_hinge'] = tuple(np.mean(left_array, axis=0).tolist())
        
        if len(right_positions) >= max(1, total_views * 0.5):
            right_array = np.array(right_positions)
            result['right_hinge'] = tuple(np.mean(right_array, axis=0).tolist())
        
        return result if result else None
