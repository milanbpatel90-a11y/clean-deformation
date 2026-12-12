"""SKU-specific, image-driven diagnostic. Catalog dimensions, manual ROIs, no metric camera calibration."""
import json,hashlib,sys,struct,io
from pathlib import Path
import cv2,numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
from mesh77 import *
import mesh77

def load_refs(root):
    meta=json.loads((root/'references/reference_acquisition.json').read_text());out={}
    for k in ('front','side','oblique'):
        p=root/'references'/f'{k}.jpg'
        if sha(p)!=meta[k]['sha256']:raise ValueError('reference hash mismatch '+k)
        im=cv2.imread(str(p));assert im is not None and list(im.shape[1::-1])==meta[k]['size'];out[k]=im
    return out,meta

def front_evidence(im,prior):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);mask=(gray<150).astype('uint8');cs,h=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE);h=h[0];outer=max(range(len(cs)),key=lambda i:cv2.contourArea(cs[i]));holes=sorted([i for i in range(len(cs)) if h[i,3]==outer],key=lambda i:cv2.contourArea(cs[i]),reverse=True)[:2];assert len(holes)==2 and min(cv2.contourArea(cs[i]) for i in holes)>50000
    holes.sort(key=lambda i:cv2.boundingRect(cs[i])[0]);sil=np.zeros(gray.shape,np.uint8);cv2.drawContours(sil,cs,outer,1,-1);out={};overlay=im.copy();theta=np.linspace(-np.pi,np.pi,128,endpoint=False);directions=np.c_[np.cos(theta),np.sin(theta)]
    for key,i in zip(('lens_image_left','lens_image_right'),holes):
        hole=np.zeros_like(sil);cv2.drawContours(hole,cs,i,1,-1);x,y,w,hh=cv2.boundingRect(cs[i]);c=np.array([x+(w-1)/2,y+(hh-1)/2]);p=np.array(prior[key])*[1.2,509/424];p-= (p.min(0)+p.max(0))/2; p=p/np.ptp(p,axis=0)*[w,hh];a=np.arctan2(p[:,1],p[:,0]);ix=np.argsort(a);expected=np.interp(theta,a[ix],np.linalg.norm(p[ix],axis=1),period=2*np.pi)
        radii=[];walls=[];good=[]
        for d,e in zip(directions,expected):
            rr=np.arange(max(0,e-45),e+100,.5);xy=np.rint(c+rr[:,None]*d).astype(int);xy[:,0]=np.clip(xy[:,0],0,gray.shape[1]-1);xy[:,1]=np.clip(xy[:,1],0,gray.shape[0]-1);hv=hole[xy[:,1],xy[:,0]]>0;sv=sil[xy[:,1],xy[:,0]]>0
            hit=rr[hv&(rr<e+30)];v=float(hit[-1]) if len(hit) else float(e);ok=abs(v-e)<22 and bool(len(hit));radii.append(v if ok else e);good.append(ok)
            exits=rr[(rr>v+3)&~sv];wall=float(exits[0]-v) if len(exits) else 25.;walls.append(np.clip(wall,8,48) if ok else 25.)
        rad=gaussian_filter1d(radii,1.1,mode='wrap');wall=gaussian_filter1d(walls,1.8,mode='wrap');pts=c+directions*rad[:,None];outerpts=c+directions*(rad+wall)[:,None]
        cv2.polylines(overlay,[np.rint(pts).astype('int32')],True,(0,220,0),2);cv2.polylines(overlay,[np.rint(outerpts).astype('int32')],True,(255,0,180),2)
        for pt,g in zip(pts,good):
            if not g:cv2.circle(overlay,tuple(np.rint(pt).astype(int)),3,(0,0,255),-1)
        out[key]={'points':pts.tolist(),'outer_points':outerpts.tolist(),'radial_wall_px':wall.tolist(),'observed_rays':int(sum(good)),'prior_fallback_rays':int(128-sum(good)),'bbox_px':[x,y,w,hh]}
    # pixels from dark front-frame component, excludes white background and brand logo; includes visible arms.
    pixels=im[(gray<200)&(sil>0)][:,::-1].astype(float);pixels=pixels[(pixels[:,0]-pixels[:,2]>8)];assert len(pixels)>1000
    # sample actual colour distribution; lighting/printing not albedo, pattern synthesized separately.
    lum=pixels@np.array([.299,.587,.114]);pal=[]
    for pct in [10,35,65,90,99]:
        target=np.percentile(lum,pct);group=pixels[abs(lum-target)<5];pal.append(np.median(group,axis=0).astype(int).tolist())
    return out,pal,overlay

def side_evidence(im):
    # Manually chosen corridor for nearer visible arm; far arm overlaps, root and tip are approximate.
    guide=np.array([[42,330],[90,286],[150,231],[215,177],[275,147],[350,132],[500,119],[700,105],[900,90],[1050,79],[1104,76]],float)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);x=np.linspace(42,1104,267);g=PchipInterpolator(guide[:,0],guide[:,1])(x);top=[];bot=[];observed=[]
    for xx,yy in zip(x,g):
        ix=int(round(xx));ys=np.arange(max(0,int(yy-25)),min(gray.shape[0],int(yy+32)));valid=ys[gray[ys,ix]<155]
        if len(valid)<5:top.append(yy-7);bot.append(yy+7);observed.append(False);continue
        # nearest contiguous dark run to guide, rather than unioning both arms.
        runs=np.split(valid,np.where(np.diff(valid)>1)[0]+1);r=min(runs,key=lambda z:np.min(abs(z-yy)));top.append(r[0]);bot.append(r[-1]);observed.append(len(r)>=5)
    top=gaussian_filter1d(top,4);bot=gaussian_filter1d(bot,4);center=np.c_[x,(top+bot)/2];thick=bot-top+1
    if sum(observed)<.9*len(x):raise ValueError('insufficient side evidence')
    overlay=im.copy();cv2.polylines(overlay,[np.rint(np.c_[x,top]).astype('int32')],False,(255,0,180),2);cv2.polylines(overlay,[np.rint(np.c_[x,bot]).astype('int32')],False,(255,0,180),2);cv2.polylines(overlay,[np.rint(center).astype('int32')],False,(0,220,0),2)
    return {'centerline_px':center[::-1].tolist(),'vertical_thickness_px':thick[::-1].tolist(),'observed_columns':sum(observed),'columns':len(x),'roi_guide_px':guide.tolist(),'method':'seeded dark-pixel run; near-arm only; overlap, distal endpoint and thickness uncertain'},overlay

def rim_variable(q,outer,center):
    d=q-center;rx,ry=np.max(abs(d),axis=0);inner=center+d*(np.array([rx,ry])-.2)/[rx,ry]
    rings=[np.c_[outer,np.full(len(q),2.175)],np.c_[inner,np.full(len(q),2.175)],np.c_[inner,np.full(len(q),-2.175)],np.c_[outer,np.full(len(q),-2.175)]]
    v,f=rings_surface(rings+[rings[0]]);return mesh(v,f)

def temple_from_side(a,side,pivot,evidence):
    p=np.asarray(evidence['centerline_px']);p=p-p[0];d=np.c_[-p[:,1],p[:,0]]; # y up, z rear negative
    t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(d,axis=0),axis=1))];t/=t[-1];ts=np.linspace(0,1,67);yz=PchipInterpolator(t,d,axis=0)(ts);thick=PchipInterpolator(t,evidence['vertical_thickness_px'])(ts)
    # preserve source splay as a prior; measured side only constrains sagittal projection.
    sign=np.sign(pivot[0]);x=sign*2.6*ts;factor=brentq(lambda k:np.linalg.norm(np.diff(np.c_[x,yz*k],axis=0),axis=1).sum()-145,.05,.3);c=np.asarray(pivot)+np.c_[x,yz*factor]; tangent=np.gradient(c,axis=0);tangent/=np.linalg.norm(tangent,axis=1)[:,None];theta=np.linspace(0,2*np.pi,10,endpoint=False);rings=[]
    for i,(q,v) in enumerate(zip(c,tangent)):
        u=np.array([1.,0,0]);u-=u.dot(v)*v;u/=np.linalg.norm(u);w=np.cross(v,u);ry=np.clip(thick[i]*factor*abs(v[2])/2,.8,3.2);rx=1.35+ .4*(1-ts[i]);blend=min(1,ts[i]/.045);ry=(1-blend)*1.9+blend*ry
        rings.append(q+np.cos(theta)[:,None]*u*rx+np.sin(theta)[:,None]*w*ry)
    return tube(rings),c,{'stations':len(c),'arc_length_mm':float(np.linalg.norm(np.diff(c,axis=0),axis=1).sum()),'side_scale_mm_per_px':factor,'distal_drop_mm':float(c[0,1]-c[-1,1]),'mirrored_prior':True}

def main(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True);ims,meta=load_refs(root);prior=json.loads((root/'reference.json').read_text());f,pal,fo=front_evidence(ims['front'],prior);s,so=side_evidence(ims['side']);cv2.imwrite(str(out/'front_overlay.jpg'),fo);cv2.imwrite(str(out/'side_overlay.jpg'),so)
    ref=dict(prior);ref['palette_srgb']=pal;ref['palette_evidence']='sampled source photo pixels, not intrinsic albedo; pattern procedural';ref['evidence']='pixel-derived seeded contours from exact catalog reference';a=Asset(root/'templates/round_acetate.glb');parts,mats,pivots,curves,details=build77(a,prior)
    for side in ['Left','Right']:
        sign=np.sign(pivots[side][0]);key='lens_image_right' if sign>0 else 'lens_image_left';e=f[key];p=np.asarray(e['points']);p[:,1]*=-1;ctr=(p.min(0)+p.max(0))/2;sf=np.array([50,44])/np.ptp(p,axis=0);center=np.array([sign*34.5,0]);q=(p-ctr)*sf+center
        if not Polygon(q).is_valid:raise ValueError('invalid lens contour')
        op=np.asarray(e['outer_points']);op[:,1]*=-1;d=(op-ctr)*sf+center-q;outer=q+d; # variable outer shape, force lateral frame span to nominal and preserve positive wall.
        # rescale outward margin globally on each rim to satisfy 125mm front width.
        k=brentq(lambda k:np.max(sign*(q+k*d)[:,0])-62.5,0.01,10);outer=q+k*d
        if not Polygon(outer).is_valid or not Polygon(outer).contains(Polygon(q)):raise ValueError('unsafe variable rim')
        parts[side+'Lens']=tube([np.c_[q,np.full(len(q),z)] for z in [-.375,-.025]]);parts[side+'Rim']=rim_variable(q,outer,center)
        parts[side+'Temple'],curves[side],details[side]=temple_from_side(a,side,pivots[side],s)
    # Narrow prior bridge only if both rim contacts remain and lens contacts clear.
    bridge=parts['Bridge'].copy();bridge_factor=1.0
    for k in np.linspace(1,.78,23):
        candidate=bridge.copy();candidate.vertices[:,0]*=k
        if all(cross_screen(candidate,parts[n+'Lens'])[0]==0 and cross_screen(candidate,parts[n+'Rim'])[0]>0 for n in ['Left','Right']):
            parts['Bridge']=candidate;bridge_factor=float(k);break
    path=out/'Jigu_V78_Image_Driven_Diagnostic.glb';export(a,parts,mats,pivots,path);patch_glb(path,parts,ref)
    raw=path.read_bytes();n=struct.unpack_from('<I',raw,12)[0];j=json.loads(raw[20:20+n]);b=raw[28+n:];j['asset']['generator']='Jigu V7.8 seeded image-driven diagnostic';j['extras'].update({'front_contour':'seeded threshold/radial candidates','material':'photo-sampled palette, procedural pattern','photo_reconstruction':False,'multi_view_reconstruction':False,'side_profile':'single near-arm image, mirrored prior','production_ready':False});r=json.dumps(j,separators=(',',':')).encode();r+=b' '*((-len(r))%4);path.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(r)+len(b))+struct.pack('<II',len(r),0x4e4f534a)+r+struct.pack('<II',len(b),0x004e4942)+b)
    rt=roundtrip(path,parts);val=validate(parts);report={'version':'7.8.0','sku':'P101235','references':meta,'front':f,'side':s,'palette_srgb':pal,'geometry':dimensions(parts,details),'bridge_prior_x_factor':bridge_factor,'temples':details,'hinges_mm':pivots,'centerlines_mm':{k:v.tolist() for k,v in curves.items()},'validation':val,'roundtrip':rt,'sha256':sha(path),'production_ready':False,'limitations':['SKU-specific manual ROI seeds; not generic segmentation','Near-arm side profile mirrored; no verified anatomical identity or full 3D pose','Oblique photo inspected, not optimized','Catalog targets imposed; no physical ground truth','Outer rim inferred with capped radial exits; hidden/occluded arcs rely on priors','Bridge and hinges retained as priors, nose pads absent','Photo colour palette, not exact texture or intrinsic material','Contact screening limited; commercial rights unverified']};(out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps({'geometry':report['geometry'],'temples':details,'rays':{k:v['observed_rays'] for k,v in f.items()},'columns':s['observed_columns'],'intra':val['intra_component_flags'],'unexpected':val['unexpected_cross_component_flags']},indent=2));return report
if __name__=='__main__':main(*sys.argv[1:3])
