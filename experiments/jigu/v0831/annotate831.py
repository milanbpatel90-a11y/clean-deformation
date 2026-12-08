"""Review-only proposals. No automatic approval; unknown is 255. Catalog view is a supplied prior."""
import argparse, json, hashlib, shutil, collections
from pathlib import Path
import cv2, numpy as np
from PIL import Image,ImageDraw

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dil(m,r):return cv2.dilate(m.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0
def ero(m,r):return cv2.erode(m.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0
def components(m,minarea=10):
 n,l,s,c=cv2.connectedComponentsWithStats(m.astype('uint8'));return [(l==i,s[i],c[i]) for i in sorted(range(1,n),key=lambda i:s[i,4],reverse=True) if s[i,4]>=minarea]
def bbox(m):
 y,x=np.where(m);return (int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)) if len(x) else None
def overlap(a,b):return np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b))
def foreground(im):
 h,w=im.shape[:2];b=max(4,min(h,w)//35);edge=np.concatenate([im[:b].reshape(-1,3),im[-b:].reshape(-1,3),im[:,:b].reshape(-1,3),im[:,-b:].reshape(-1,3)]).astype(float);bg=np.median(edge,axis=0);d=np.linalg.norm(im.astype('float32')-bg,axis=2);t=max(13,np.percentile(np.linalg.norm(edge-bg,axis=1),95)+8);fg=d>t;fg=cv2.morphologyEx(fg.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))>0;fg=np.logical_or.reduce([m for m,s,c in components(fg,max(14,h*w//15000))],axis=0) if fg.any() and components(fg,max(14,h*w//15000)) else np.zeros((h,w),bool);return fg,d,bg

def lens_candidates(fg,temple,cat,box,view,ext):
 x0,y0,x1,y1=box;w=x1-x0;h=y1-y0;out=[];H,W=fg.shape
 def add(m,src):
  if not m.any():return
  x,y,a,b=bbox(m);area=m.sum();pw=a-x;ph=b-y
  if area<.025*w*h or pw<.13*w or ph<.29*h or pw>.67*w or area/(pw*ph)<.48:return
  if any(overlap(m,q[0])>.83 for q in out):return
  out.append((m,src))
 if ext:
  for key in ('sam_lens','gd_lens'):
   for m,s,c in components(ext.get(key,np.zeros_like(fg)),40):add(m,key)
 # Enclosed apertures; bridge and temple strokes can divide a lens, so remove only supported temple pixels for hole detection.
 for mm in [fg,fg&~temple]:
  mm=cv2.morphologyEx(mm.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))>0
  cs,hi=cv2.findContours(mm.astype('uint8'),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
  if hi is not None:
   for j,p in enumerate(cs):
    if hi[0,j,3]<0:continue
    q=np.zeros_like(fg,np.uint8);cv2.drawContours(q,[cv2.convexHull(p)],0,1,-1);add(q>0,'aperture')
 if cat=='sunglasses':
  # Split filled lobes by opening, then use their actual connected support and an inset for the uncertain rim boundary.
  for frac in [.09,.14,.20,.26]:
   k=max(3,int(h*frac)|1);op=cv2.morphologyEx(fg.astype('uint8'),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))>0
   for q,s,c in components(op,100)[:5]:add(ero(q,max(2,int(h*.018))),'opaque_lobe')
 if view==2:return [] # no reliable anatomical lens identity from side alone
 best=None
 for i,(a,sa) in enumerate(out):
  for b,sb in out[i+1:]:
   if overlap(a,b)>.02:continue
   aa,bb=sorted([(a,sa),(b,sb)],key=lambda q:bbox(q[0])[0]);A,B=bbox(aa[0]),bbox(bb[0]);aw,ah=A[2]-A[0],A[3]-A[1];bw,bh=B[2]-B[0],B[3]-B[1];gap=B[0]-A[2];span=B[2]-A[0]
   if gap<-.025*w or gap>.30*w or span<.48*w or min(ah,bh)/max(ah,bh)<.47 or min(aw,bw)/max(aw,bw)<.39:continue
   if abs((A[1]+A[3]-B[1]-B[3])/2)>.38*h:continue
   score=(aa[0].sum()+bb[0].sum())/(w*h)+.20*min(aw,bw)/max(aw,bw)+.08*(aa[1].startswith('sam')+bb[1].startswith('sam'))
   if best is None or score>best[0]:best=(score,[aa,bb])
 return best[1] if best else []

def proposal(im,old,hint,row,ext=None):
 fg,dist,bg=foreground(im);h,w=fg.shape;ext=ext or {};box=bbox(fg);m=np.full(fg.shape,255,np.uint8);neutral=np.zeros_like(m);notes=[];sources=[]
 if box is None:return m,neutral,{'flags':['foreground_missing'],'class_pixels':{},'priority':'high'}
 x0,y0,x1,y1=box;bw=x1-x0;bh=y1-y0;view=int(row['view']);cat=row['category'];yy,xx=np.indices(fg.shape);mid=(x0+x1)/2
 # Restrict teacher to actual visible contrast; never assign a hidden or unresolved component by hallucinating a mesh.
 teacher=hint>127;temple=teacher&dil(fg,2)
 if ext:
  other=ext.get('sam_temple',np.zeros_like(fg))|ext.get('gd_temple',np.zeros_like(fg));temple=(temple|other)&dil(fg,2)
  sources+=['external_masks_available']
 neutral[temple]=3
 if teacher.any() and temple.sum()/teacher.sum()<.65:notes.append('temple_teacher_low_foreground_agreement')
 # Near-white pixels outside a filled silhouette are background. Interior transparent apertures remain reserved for lens/unknown.
 support=fg.copy();cs,_=cv2.findContours(fg.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);filled=np.zeros_like(m);cv2.drawContours(filled,cs,-1,1,-1);support|=filled>0
 if ext:support|=ext.get('sam_full',np.zeros_like(fg))|ext.get('gd_full',np.zeros_like(fg))
 m[(~dil(support,3))&(dist<16)]=0
 if view==2:
  # Side tracks are neutral, never assign wearer-side from left/right image position.
  notes.append('side_anatomical_identity_requires_confirmation');neutral[fg&~temple]=7
 else:
  if view==0 and (old==1).any() and (old==2).any() and not (ext.get('sam_lens',np.zeros_like(fg)).any() or ext.get('gd_lens',np.zeros_like(fg)).any()):
   pair=[(old==2,'V83_front'),(old==1,'V83_front')];sources.append('existing_front_proposal')
  else:pair=lens_candidates(fg,temple,cat,box,view,ext)
  if len(pair)!=2 and view==0 and (old==1).any() and (old==2).any():pair=[(old==2,'V83_front_fallback'),(old==1,'V83_front_fallback')]
  if len(pair)==2:
   L,R=[a[0] for a in pair];A,B=bbox(L),bbox(R);sources.extend([a[1] for a in pair]);r=max(3,int(min(A[2]-A[0],B[2]-B[0])*.10));# preserve true front/rear anatomical conventions; oblique is a review hypothesis
   codes=(2,1,4,3,7,6,9,8,11,10) if view!=3 else (1,2,3,4,6,7,8,9,10,11)
   lc,rc,lr,rr,lt,rt,lh,rh,ln,rn=codes
   m[L]=lc;m[R]=rc
   # Treat optical through-lens overlaps as unknown unless the teacher is supported and the reviewer assigns layer priority.
   overlap_t=temple&(L|R);m[overlap_t]=255
   nearL=dil(L,r)&~(L|R);nearR=dil(R,r)&~(L|R);rimL=fg&nearL&~nearR&~temple;rimR=fg&nearR&~nearL&~temple
   # SAM rim and GD frame can support faint observed edges, but only close to lens outlines.
   extra_rim=(ext.get('sam_rim',np.zeros_like(fg))|ext.get('gd_frame',np.zeros_like(fg)))&dil(fg,2)&~temple
   rimL|=extra_rim&nearL&~nearR;rimR|=extra_rim&nearR&~nearL
   m[rimL]=lr;m[rimR]=rr
   # Include both bridge bars, but only observed pixels between lens outlines.
   gaplo=A[2]-max(2,r//3);gaphi=B[0]+max(2,r//3);bridge=fg&(xx>=gaplo)&(xx<gaphi)&(yy>=min(A[1],B[1])-r)&(yy<min(A[3],B[3]))&~(L|R|temple)
   m[bridge]=5;neutral[bridge]=4
   # Only visible teacher regions away from both lens outlines; side identity proposed using nearest outboard endpoint.
   outside=temple&~dil(L|R,2);m[outside&(xx<mid)]=lt;m[outside&(xx>=mid)]=rt
   # Oblique far arm may cross midline: leave long crossing components neutral rather than split them.
   for c,s,cent in components(outside,15):
    if s[0]<mid-r and s[0]+s[2]>mid+r:m[c]=255
   if view==3:
    # Folded temples can cross and their projected x-position is not reliable anatomy.
    m[outside]=255
    notes.append('folded_temple_identity_requires_confirmation')
   # Hardware requires explicit model evidence; use external hints only if localized around visible lens boundaries.
   for key,classes,region in [('sam_hinge',(lh,rh),fg&~(L|R)),('sam_pad',(ln,rn),dil(L|R,r)&~temple)]:
    for c,s,cent in components(ext.get(key,np.zeros_like(fg)),8):
     if c.sum()>.025*bw*bh:continue
     q=c&region
     if q.sum()<.45*c.sum():continue
     if key=='sam_hinge' and abs(cent[0]-mid)<.26*bw:continue
     if key=='sam_pad' and abs(cent[0]-mid)>.25*bw:continue
     m[q]=classes[0 if cent[0]<mid else 1]
   if view==0:
    # Retain original hinge proposals only where foreground supports them; no invented nose pads.
    for k in [8,9]:m[(old==k)&fg&~(L|R)&~bridge&~temple]=k
   notes.append('verify_catalog_view_and_wearer_identity')
   if view==1:notes.append('oblique_side_identity_is_hypothesis')
  else:notes.append('lens_pair_unresolved');neutral[fg&~temple]=7
 # Neutral candidates are clickable masks: preserve teacher overlap for review, but not automatically assign anatomy.
 if ext:
  for key,k in [('gd_lens',1),('sam_lens',1),('sam_rim',2),('gd_rim',2),('sam_bridge',4),('sam_hinge',5),('sam_pad',6)]:
   if key in ext:neutral[ext[key]&dil(support,2)]=k
 neutral[(neutral==0)&fg&(m==255)]=7
 # Separate connected candidates, one click applies only selected candidate's UNKNOWN pixels; existing labels not overwritten.
 regions=np.zeros_like(m,dtype=np.uint16);region_info=[];idx=1
 for k in range(1,8):
  for c,s,cent in components(neutral==k,8)[:24]:
   if idx>=255:break
   regions[c]=idx;region_info.append({'id':idx,'kind':k,'pixels':int(c.sum())});idx+=1
 cnt={str(k):int((m==k).sum()) for k in [*range(12),255]};unresolved=float(((m==255)&support).sum()/max(1,support.sum()));assigned=int(np.sum((m>0)&(m<12)))
 if assigned==0:notes.append('no_anatomical_component_auto_assigned')
 if not cnt['10'] or not cnt['11']:notes.append('nose_pad_visibility_unverified')
 if not cnt['8'] or not cnt['9']:notes.append('hinge_visibility_unverified')
 if unresolved>.25:notes.append('high_unresolved_foreground')
 if view==3:notes.append('rear_lens_occlusion_review_required')
 q={'flags':notes,'class_pixels':cnt,'assigned_pixels':assigned,'unknown_fraction':cnt['255']/m.size,'unresolved_support_fraction':unresolved,'teacher_foreground_agreement':float(temple.sum()/max(1,teacher.sum())),'priority':'high' if view in (2,3) or assigned==0 or unresolved>.25 or 'temple_teacher_low_foreground_agreement' in notes else 'review','sources':sorted(set(sources+['V6.3_cached_temple_hint','geometry'])),'regions':region_info,'approved':False}
 return m,regions.astype(np.uint8),q

def run(root,out,external=None):
 root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True);manifest=json.loads((root/'manifest.json').read_text());
 for n in ['images','hints']:shutil.copytree(root/n,out/n,dirs_exist_ok=True)
 for n in ['proposals','regions']: (out/n).mkdir(exist_ok=True)
 audit=[]
 for r in manifest['rows']:
  i=r['id'];p=root/'images'/f'{i}.jpg';o=root/'proposals'/f'{i}.png';t=root/'hints'/f'{i}.png';assert sha(p)==r['review_image_sha256'] and sha(o)==r['proposal_sha256'] and sha(t)==r['hint_sha256'];im=cv2.imread(str(p));old=cv2.imread(str(o),0);hint=cv2.imread(str(t),0);ext={}
  if external:
   e=Path(external)/f'{i}.npz'
   if e.exists():
    with np.load(e,allow_pickle=False) as z:
     assert str(z['image_sha256'])==sha(p);ext={k:z[k].astype(bool) for k in z.files if k!='image_sha256'};assert all(a.shape==old.shape for a in ext.values())
  m,reg,q=proposal(im,old,hint,r,ext);assert m.shape==old.shape and np.isin(m,[*range(12),255]).all();cv2.imwrite(str(out/'proposals'/f'{i}.png'),m);cv2.imwrite(str(out/'regions'/f'{i}.png'),reg);q.update({'id':i,'view':r['view'],'split':r['split'],'old_assigned':int(((old>0)&(old<12)).sum()),'old_unknown_fraction':float((old==255).mean()),'external_keys':sorted(ext)});audit.append(q);r['proposal_sha256']=sha(out/'proposals'/f'{i}.png');r['region_sha256']=sha(out/'regions'/f'{i}.png');r['proposal_source']='V8.3.1 preliminary geometry + cached V6.3'+(' + external model evidence' if ext else '')+'; NOT approved';r['status']='pending_review';r['qa']=q
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2));(out/'qa.json').write_text(json.dumps(audit,indent=2));summary={'images':len(audit),'with_anatomical_proposals':sum(a['assigned_pixels']>0 for a in audit),'with_neutral_regions':sum(bool(a['regions']) for a in audit),'prior_with_anatomical_proposals':sum(a['old_assigned']>0 for a in audit),'approved':0,'external_images':sum(bool(a['external_keys']) for a in audit),'by_view':{},'class_image_counts':{str(k):sum(a['class_pixels'].get(str(k),0)>0 for a in audit) for k in range(1,12)}}
 for v in range(4):
  a=[x for x in audit if int(x['view'])==v];summary['by_view'][str(v)]={'images':len(a),'anatomical_proposals':sum(x['assigned_pixels']>0 for x in a),'mean_unknown_before':float(np.mean([x['old_unknown_fraction'] for x in a])),'mean_unknown_after':float(np.mean([x.get('unknown_fraction',1) for x in a]))}
 (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('out');p.add_argument('--external');a=p.parse_args();run(a.root,a.out,a.external)
