import json, hashlib, math
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image


def bbox(m):
    y,x=np.where(m)
    return None if not len(x) else [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]


def area(m): return int(m.sum())
def overlap(a,b): return area(a & b)/max(1,area(a | b))
def inside(a,b): return area(a & b)/max(1,area(a))
def cc(m):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype('uint8'),connectivity=8)
    indices=sorted((i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=8),key=lambda i:stats[i,cv2.CC_STAT_AREA],reverse=True)[:40]
    return [lab==i for i in indices]
def union(ms,shape):
    return np.logical_or.reduce(ms) if ms else np.zeros(shape,bool)
def dilate(m,r):
    r=max(1,int(r)); k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
    return cv2.dilate(m.astype('uint8'),k)>0

def load_mask(p,shape,issues):
    if not p.exists(): return None
    try:
        m=np.asarray(Image.open(p).convert('L'))>127
        if m.shape!=shape:
            issues.append('shape_mismatch:'+p.name); return None
        return m if m.any() else None
    except Exception:
        issues.append('unreadable_mask:'+p.name); return None

def load_group(folder,name,shape,issues):
    return [m for p in sorted(folder.glob(name+'_*.png')) if (m:=load_mask(p,shape,issues)) is not None]

def geometry(whole,frame,lens_draft,leg_draft,temples,bridges):
    shape=whole.shape; masks={}; flags=[]; evidence={}; metrics={}; view='undetermined'
    B=bbox(whole)
    if B is None: return masks,evidence,metrics,view,['no_sam_eyewear']
    x0,y0,x1,y1=B; bw=x1-x0; bh=y1-y0; box_area=bw*bh
    masks['eyewear']=whole; evidence['eyewear']='SAM3'; metrics['eyewear_bbox_px']=B
    # Small tolerance is only for checking agreement, never used to invent a component.
    support=dilate(whole,max(1,round(bw*.012)))
    if frame.any():
        if inside(frame,support)>=.85:
            masks['frame_candidate']=frame; evidence['frame_candidate']='SAM3 frame prompt'; metrics['frame_candidate_bbox_px']=bbox(frame)
        else: flags.append('frame_outside_eyewear')
    else: flags.append('missing_sam_frame')
    # Holes in the frame are independent geometric evidence. Do not close gaps or fill open rims.
    holes=[]
    if 'frame_candidate' in masks:
        for h in cc(~frame):
            b=bbox(h)
            if b[0]>0 and b[1]>0 and b[2]<shape[1] and b[3]<shape[0]: holes.append(h)
    def lens_ok(m):
        b=bbox(m)
        if not b: return False
        w,h=b[2]-b[0],b[3]-b[1]
        return .015<=area(m)/box_area<=.48 and .45<=w/max(h,1)<=3 and inside(m,support)>=.8
    seeds=[m for m in cc(lens_draft) if lens_ok(m)]
    pairs=[]
    for i,a in enumerate(seeds[:8]):
        for b in seeds[i+1:8]:
            a1,b1=sorted([a,b],key=lambda m:bbox(m)[0])
            A,C=bbox(a1),bbox(b1); aw,ah=A[2]-A[0],A[3]-A[1]; cw,ch=C[2]-C[0],C[3]-C[1]
            gap=C[0]-A[2]
            dy=abs((A[1]+A[3]-C[1]-C[3])/2)
            if gap<0 or gap>.30*bw or dy>.22*max(ah,ch) or min(aw,cw)/max(aw,cw)<.65 or min(ah,ch)/max(ah,ch)<.65: continue
            if (C[2]-A[0])<.55*bw: continue
            score=area(a1)+area(b1)
            pairs.append((score,a1,b1))
    if pairs:
        _,a,b=max(pairs,key=lambda p:p[0]); view='front_like_unverified'
        lens_masks=[]
        for side,seed in [('image_left',a),('image_right',b)]:
            matches=[m for m in holes if lens_ok(m) and overlap(m,seed)>=.55]
            if matches:
                m=max(matches,key=lambda h:overlap(h,seed)); src='GlassesDetector lens + SAM3 frame enclosed aperture'; agreement=overlap(m,seed)
                if agreement<.75: flags.append(side+'_aperture_disagreement')
            else:
                m=seed; src='GlassesDetector lens only'; agreement=None; flags.append(side+'_lens_no_aperture_confirmation')
            name='lens_'+side; masks[name]=m; evidence[name]=src; lens_masks.append(m)
            z=bbox(m); metrics[name]={'bbox_px':z,'width_px':z[2]-z[0],'height_px':z[3]-z[1],'aperture_iou':agreement}
        L,R=lens_masks; A,C=bbox(L),bbox(R)
        if A[2]>C[0] or area(L & R)>0:
            flags.append('refined_lenses_overlap'); view='undetermined'
        else: metrics['projected_interlens_gap_px']=C[0]-A[2]
        if 'frame_candidate' in masks and view!='undetermined':
            radius=max(2,round(min(A[2]-A[0],C[2]-C[0])*.13))
            f=frame & ~(L|R)
            dl,dr=dilate(L,radius),dilate(R,radius)
            for side,lens,near,other in [('image_left',L,dl,dr),('image_right',R,dr,dl)]:
                rim=f & near & ~other
                # Measured frame pixels only, not a synthetic ring.
                if area(rim)>max(8,.004*area(lens)):
                    name='rim_'+side; masks[name]=rim; evidence[name]='SAM3 frame pixels near lens boundary'; flags.append(name+'_boundary_unverified')
                else: flags.append(side+'_rim_missing')
            if C[0]>A[2]:
                region=np.zeros(shape,bool); top=min(A[1],C[1]); bottom=min(A[3],C[3]); region[max(0,top-radius):min(shape[0],top+int(.72*(bottom-top))+radius),max(0,A[2]-radius):min(shape[1],C[0]+radius)]=True
                bridge=f & region & union(bridges,shape)
                if area(bridge)>5:
                    masks['bridge_candidate']=bridge; evidence['bridge_candidate']='SAM3 bridge intersected with observed frame in interlens region'; flags.append('bridge_boundary_unverified')
                else: flags.append('bridge_not_supported')
    else: flags.append('no_plausible_two_lens_pair')
    # Preserve distinct temple candidates, reject overlapping duplicates and short blobs.
    accepted=[]
    for m in sorted(temples,key=area,reverse=True):
        z=bbox(m)
        if not z: continue
        w,h=z[2]-z[0],z[3]-z[1]
        if max(w,h)<.25*bw or max(w,h)/max(1,min(w,h))<1.6 or inside(m,support)<.8: continue
        if not leg_draft.any() or inside(m,dilate(leg_draft,max(1,round(bw*.015))))<.5: continue
        if any(overlap(m,t)>.45 or max(inside(m,t),inside(t,m))>.8 for t in accepted): continue
        accepted.append(m)
        if len(accepted)==2: break
    for i,m in enumerate(accepted):
        name=f'temple_candidate_{i}'; masks[name]=m; evidence[name]='SAM3 temple + GlassesDetector leg agreement'; metrics[name]={'bbox_px':bbox(m),'projected_extent_px':max(bbox(m)[2]-bbox(m)[0],bbox(m)[3]-bbox(m)[1])}
    if not accepted: flags.append('temples_not_supported_or_not_visible')
    if accepted and view=='undetermined': view='side_or_oblique_candidate_unverified'
    flags+=['anatomical_side_unverified','hinge_and_nose_pad_not_validated','no_physical_scale']
    return masks,evidence,metrics,view,flags

def rle(m):
    # COCO uncompressed RLE uses column-major pixel order, starting with background.
    a=m.astype(np.uint8).ravel(order='F'); edges=np.flatnonzero(np.diff(a))+1
    counts=np.diff(np.r_[0,edges,len(a)]).tolist()
    if a[0]: counts.insert(0,0)
    return {'size':list(m.shape),'counts':counts}

def run(root,limit=10):
    root=Path(root); pilot=pd.read_csv(root/'sam3_product_pilot.csv'); samroot=root/'sam3_product_masks_v2'; draftroot=root/'draft_masks'
    assert samroot.is_dir() and draftroot.is_dir(), 'Missing source mask folders'
    assert 'split' in pilot and pilot['split'].eq('train').all(), 'Training-only pilot required'
    pilot=pilot.head(limit); out=root/'hybrid_v1_pilot'; out.mkdir(exist_ok=True)
    rows=[]; annotations=[]
    for _,row in pilot.iterrows():
        rel=str(row['image']); path=root/rel; key=path.stem+'_'+hashlib.sha256(rel.encode()).hexdigest()[:8]; folder=out/key; folder.mkdir(exist_ok=True)
        issues=[]
        try:
            im=np.array(Image.open(path).convert('RGB')); shape=im.shape[:2]; empty=np.zeros(shape,bool)
            samdir=samroot/path.stem; draftdir=draftroot/path.stem
            groups={n:load_group(samdir,n,shape,issues) for n in ('eyewear','frame','temple','bridge')}
            drafts={n:load_mask(draftdir/(n+'.png'),shape,issues) for n in ('lenses','legs')}
            whole=union(groups['eyewear'],shape) if len(groups['eyewear'])==1 else empty
            if len(groups['eyewear'])!=1: issues.append('ambiguous_or_missing_eyewear_instance')
            masks,ev,measure,view,flags=geometry(whole,union(groups['frame'],shape),drafts['lenses'] if drafts['lenses'] is not None else empty,drafts['legs'] if drafts['legs'] is not None else empty,groups['temple'],groups['bridge'])
            issues+=flags
            for stale in folder.glob('candidate_*.png'): stale.unlink() # only own generated output
            overlay=im.copy(); colors=[(72,200,255),(255,160,40),(30,210,100),(240,80,150),(170,120,255),(255,210,60),(50,180,180),(250,90,70)]
            objects=[]
            for j,(name,m) in enumerate(masks.items()):
                filename='candidate_'+name+'.png'; Image.fromarray(m.astype('uint8')*255).save(folder/filename)
                # Store contours with hierarchy so holes and disconnected regions are preserved.
                contours,hier=cv2.findContours(m.astype('uint8'),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
                objects.append({'component':name,'mask_file':filename,'source':ev[name],'bbox_xyxy_exclusive':bbox(m),'area_px':area(m),'rle':rle(m),'contours':[c.reshape(-1,2).tolist() for c in contours],'hierarchy':hier.tolist() if hier is not None else [],'status':'draft'})
                if name!='eyewear': overlay[m]=(.6*overlay[m]+.4*np.asarray(colors[j%len(colors)])).astype('uint8')
            Image.fromarray(overlay).save(folder/'overlay.jpg')
            info={'image':rel,'view':view,'status':'candidate_only_review_required','flags':issues,'pixel_measurements':measure,'physical_measurements_mm':None,'objects':objects}
            (folder/'annotations.json').write_text(json.dumps(info,indent=2)); annotations.append(info)
            rows.append({'image':rel,'folder':key,'view':view,'mask_count':len(masks),'lens_pair':all(n in masks for n in ('lens_image_left','lens_image_right')),'temple_candidates':sum(n.startswith('temple_candidate') for n in masks),'status':info['status'],'flags':';'.join(issues)})
        except Exception as e:
            rows.append({'image':rel,'folder':key,'status':'error','flags':str(e)})
        pd.DataFrame(rows).to_csv(out/'quality_report.csv',index=False)
        print(f'{len(rows)}/{len(pilot)}: {rows[-1]["status"]}',flush=True)
    print('Saved:',out)
    return pd.DataFrame(rows),out
