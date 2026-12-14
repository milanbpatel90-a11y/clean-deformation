"""Reopen actual GLBs, report fitting-only outer silhouette diagnostic and preview."""
from v8 import *
from PIL import Image,ImageDraw
from solver73 import resample

def rgb_material(j,name):
 node=next(n for n in j['nodes'] if n['name']==name);p=j['meshes'][node['mesh']]['primitives'][0];m=j['materials'][p['material']];v=np.array(m.get('pbrMetallicRoughness',{}).get('baseColorFactor',[.3,.3,.3,1]));x=v[:3];rgb=np.where(x<=.0031308,x*12.92,1.055*np.maximum(x,0)**(1/2.4)-.055);return np.clip(rgb,0,1),v[3]
def unpack(path):
 b=path.read_bytes();n=struct.unpack_from('<I',b,12)[0];return json.loads(b[20:20+n])
def render(scene,j,side=False,size=(320,150)):
 w,h=size;parts=scene.geometry;xyz=np.vstack([m.vertices for m in parts.values()]);proj=lambda v:np.c_[-v[:,2],-v[:,1]] if side else np.c_[v[:,0],-v[:,1]];xy=proj(xyz);lo=xy.min(0);hi=xy.max(0);k=min((w-16)/max(1e-6,hi[0]-lo[0]),(h-16)/max(1e-6,hi[1]-lo[1]));offset=np.array([w,h])/2-(lo+hi)*k/2;im=Image.new('RGB',size,(244,244,244));d=ImageDraw.Draw(im);tri=[]
 for n,m in parts.items():
  col,alpha=rgb_material(j,n);p=proj(m.vertices)*k+offset;depth=m.vertices[:,0] if side else m.vertices[:,2];norm=m.face_normals;light=np.array([.35,.55,.75]);light/=np.linalg.norm(light);shade=.48+.52*np.abs(norm@light);c=np.clip(col[None,:]*shade[:,None],0,1);c=(c*alpha+np.array([.9,.9,.9])*(1-alpha))*255
  for i,f in enumerate(m.faces):
   if 'Lens' in n and alpha<.2:continue
   tri.append((float(depth[f].mean()),[tuple(q) for q in p[f]],tuple(c[i].astype(int))))
 for _,p,c in sorted(tri,key=lambda z:z[0]):d.polygon(p,fill=c)
 return im

def photo_tile(p,size):
 im=Image.open(p).convert('RGB');im.thumbnail(size);tile=Image.new('RGB',size,'#f4f4f4');tile.paste(im,((size[0]-im.width)//2,(size[1]-im.height)//2));return tile

def audit(root,folder_name="report"):
 root=Path(root);s=json.loads((root/folder_name/'summary.json').read_text());result=[];tile=(300,135);mont=Image.new('RGB',(tile[0]*4, (tile[1]+25)*24+30),'white');d=ImageDraw.Draw(mont)
 for i,t in enumerate(['Original front','Actual GLB front','Original side','Actual GLB side']):d.text((i*tile[0]+10,10),t,fill='black')
 row=0
 for r in s['results']:
  if r['status']!='diagnostic_export':continue
  folder=root/folder_name/r['product_group'].replace('/','_');path=folder/'diagnostic.glb';j=unpack(path);m=trimesh.load(path,force='scene');meta=json.loads(path.with_suffix('.fit.json').read_text());assert sha(path)==meta['glb_sha256'];nodes={x['name']:x for x in j['nodes']};assert np.allclose(nodes['LM_BridgeFit']['translation'],meta['bridge_anchor_m']);assert len(m.geometry)==9 and all(g.is_watertight and g.is_winding_consistent and np.isfinite(g.vertices).all() for g in m.geometry.values());front=observe(root/'fresh'/r['front']);pol=front['pair']['polys'];target=np.vstack(pol);ls=np.vstack([m.geometry[k].vertices[:,:2] for k in ['LeftLens','RightLens']]);lxy=ls.copy();lxy[:,1]*=-1;k=np.ptp(target[:,0])/np.ptp(lxy[:,0]);off=(target.min(0)+target.max(0))/2-(lxy.min(0)+lxy.max(0))*k/2
  pred=np.zeros(front['mask'].shape,np.uint8);lens=pred.copy()
  for name,g in m.geometry.items():
   if name.endswith('Temple'):continue
   xy=g.vertices[:,:2].copy();xy[:,1]*=-1;pts=np.rint(xy*k+off).astype('int32');canvas=lens if name.endswith('Lens') else pred
   for face in g.faces:cv2.fillConvexPoly(canvas,pts[face],1)
  # Compare frame-only pixels outside the estimated lens aperture; source mask contains visible arms, hardware and shadows.
  valid=lens==0;a=(pred>0)&valid;b=(front['mask']>0)&valid;overlap=int((a&b).sum());union=int((a|b).sum());raster_iou=overlap/max(1,union);precision=overlap/max(1,int(a.sum()));recall=overlap/max(1,int(b.sum()));
  overlay=front['image'].copy();overlay[(a)&(~b)]=(80,80,230);overlay[(b)&(~a)]=(220,100,40);overlay[a&b]=(30,170,30);cv2.imwrite(str(folder/'outer_outline_audit.jpg'),overlay)
  result.append({'group':r['product_group'],'sha256':sha(path),'front_frame_foreground_iou_outside_fitted_lens':raster_iou,'precision_proxy':precision,'recall_proxy':recall,'width_mm':float(np.ptp(np.vstack([m.geometry[n].vertices for n in ['LeftRim','RightRim','Bridge']])[:,0])*1000),'vertices':sum(len(v.vertices) for v in m.geometry.values()),'faces':sum(len(v.faces) for v in m.geometry.values()),'all_watertight':True,'anchor_matches':True,'component_names':sorted(m.geometry)})
  tiles=[photo_tile(root/'fresh'/r['front'],tile),render(m,j,False,tile),photo_tile(root/'fresh'/r['side'],tile),render(m,j,True,tile)]
  for i,tileim in enumerate(tiles):mont.paste(tileim,(i*tile[0],30+row*(tile[1]+25)))
  d.text((10,30+row*(tile[1]+25)+tile[1]+5),r['product_group']+' | '+r['selected_template']+f' | foreground proxy IoU {raster_iou:.2f}',fill='black');row+=1
 mont.crop((0,0,mont.width,30+row*(tile[1]+25))).save(root/folder_name/'mesh_comparison.jpg',quality=91)
 write(root/folder_name/'export_audit.json',{'exports':len(result),'all_reopened':True,'mean_outer_foreground_proxy_iou':float(np.mean([x['front_frame_foreground_iou_outside_fitted_lens'] for x in result])),'note':'Fitting-aligned front projection, compared to pixel foreground outside fitted lens; includes shadows, arms, hardware; no independent component ground truth. Actual GLB orthographic preview not WebGL.', 'results':result})
if __name__=='__main__':
 import sys;audit(sys.argv[1] if len(sys.argv)>1 else '.',sys.argv[2] if len(sys.argv)>2 else 'report')
