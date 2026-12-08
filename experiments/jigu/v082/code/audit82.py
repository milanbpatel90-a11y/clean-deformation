"""Independent GLB reopening, embedded PNG and UV checks, fitting-image overlap and texture-aware projection preview."""
from v82 import *
from audit8 import photo_tile,rgb_material
from PIL import ImageDraw
from collections import Counter

def parse(p):
 b=Path(p).read_bytes();magic,version,total,n,kind=struct.unpack_from('<4sIIII',b);assert magic==b'glTF' and version==2 and total==len(b) and kind==0x4e4f534a;j=json.loads(b[20:20+n]);l,k=struct.unpack_from('<II',b,20+n);buf=b[28+n:];assert k==0x004e4942 and l==len(buf)==j['buffers'][0]['byteLength'];return j,buf

def extract(j,buf,i):
 v=j['bufferViews'][i];start=v.get('byteOffset',0);end=start+v['byteLength'];assert 0<=start<=end<=len(buf);return buf[start:end]
def uv_for(j,buf,p):
 a=j['accessors'][p['attributes']['TEXCOORD_0']];assert a['type']=='VEC2' and a['componentType']==5126;uv=np.frombuffer(extract(j,buf,a['bufferView']),dtype='<f4').reshape(-1,2);assert len(uv)==a['count']==j['accessors'][p['attributes']['POSITION']]['count'] and np.isfinite(uv).all() and (uv>=0).all() and (uv<=1).all();return uv

def check_texture(j,buf):
 images=[]
 for i in j.get('images',[]):
  assert i['mimeType']=='image/png';im=Image.open(io.BytesIO(extract(j,buf,i['bufferView'])));im.load();assert im.width>0 and im.height>0;images.append(np.asarray(im.convert('RGB')))
 count=0
 for n in j['nodes']:
  if 'mesh' not in n:continue
  p=j['meshes'][n['mesh']]['primitives'][0];t=j['materials'][p['material']]['pbrMetallicRoughness'].get('baseColorTexture')
  if t is None:continue
  uv_for(j,buf,p);assert 0<=j['textures'][t['index']]['source']<len(images);count+=1
 return images,count

def render(sc,j,buf,images,side=False,size=(300,135)):
 w,h=size;parts=sc.geometry;xyz=np.vstack([m.vertices for m in parts.values()]);proj=lambda v:np.c_[-v[:,2],-v[:,1]] if side else np.c_[v[:,0],-v[:,1]];xy=proj(xyz);lo=xy.min(0);hi=xy.max(0);k=min((w-12)/max(1e-6,hi[0]-lo[0]),(h-12)/max(1e-6,hi[1]-lo[1]));off=np.array([w,h])/2-(lo+hi)*k/2;im=Image.new('RGB',size,(244,244,244));d=ImageDraw.Draw(im);tri=[]
 for name,g in parts.items():
  node=next(n for n in j['nodes'] if n['name']==name);p=j['meshes'][node['mesh']]['primitives'][0];mat=j['materials'][p['material']]['pbrMetallicRoughness'];col,alpha=rgb_material(j,name);c=np.tile(col,(len(g.faces),1));tx=mat.get('baseColorTexture')
  if tx:
   uv=uv_for(j,buf,p);tex=images[j['textures'][tx['index']]['source']];# geometry is loaded without processing below, so primitive vertex order is retained
   if len(uv)==len(g.vertices):
    q=uv[g.faces].mean(1);ix=np.clip(np.rint(q[:,0]*(tex.shape[1]-1)).astype(int),0,tex.shape[1]-1);iy=np.clip(np.rint(q[:,1]*(tex.shape[0]-1)).astype(int),0,tex.shape[0]-1);c=tex[iy,ix]/255
  if 'Lens' in name and alpha<.2:continue
  norm=g.face_normals;shade=.65+.35*np.abs(norm@np.array([.3,.4,.866]));c=np.clip(c*shade[:,None]*alpha+np.array([.95,.95,.95])*(1-alpha),0,1)*255;p2=proj(g.vertices)*k+off;dep=g.vertices[:,0] if side else g.vertices[:,2]
  for i,f in enumerate(g.faces):tri.append((float(dep[f].mean()),[tuple(q) for q in p2[f]],tuple(c[i].astype(int))))
 for _,p,c in sorted(tri,key=lambda z:z[0]):d.polygon(p,fill=c)
 return im

def audit(root):
 root=Path(root);s=json.loads((root/'v82_report/summary.json').read_text());rows=s['results'];out=[];tile=(300,135);mont=Image.new('RGB',(1200,30+162*len(rows)),'white');draw=ImageDraw.Draw(mont);prev={r['group']:r for r in json.loads((root/'v81_baseline_export_audit.json').read_text())['results']};rr=0
 for i,t in enumerate(['Selected source front','GLB front: texture-sampled','Selected source side','GLB side: texture-sampled']):draw.text((300*i+10,10),t,fill='black')
 for r in rows:
  if r['status']!='diagnostic_export':continue
  d=root/'v82_report'/r['product_group'].replace('/','_');p=d/'diagnostic.glb';j,buf=parse(p);images,ntex=check_texture(j,buf);sc=trimesh.load(p,force='scene',process=False);meta=json.loads((d/'diagnostic.fit.json').read_text());assert sha(p)==meta['glb_sha256'];assert np.allclose(next(n for n in j['nodes'] if n['name']=='LM_BridgeFit')['translation'],meta['bridge_anchor_m']);assert len(sc.geometry)==9 and all(g.is_watertight and g.is_winding_consistent and np.isfinite(g.vertices).all() and (g.area_faces>0).all() and len(g.split(only_watertight=False))==1 for g in sc.geometry.values());frontpath=next(q for q in root.glob('*/'+r['front']) if q.parent.name in ['fresh','additional','novel']);sidepath=next(q for q in root.glob('*/'+r['side']) if q.parent.name in ['fresh','additional','novel']);front=old.ORIGINAL_OBSERVE(frontpath);front['ai_mask']=np.zeros_like(front['mask']);front['pair']=front['pair'] or opaque_pair(front);val=old.proxy_parts(sc.geometry,front);struct=r['temple_details']['Left']['v82_structure'];bs=r.get('bridge_stage2',{});screen0=bs.get('screen') or r['attempts'][-1]['mesh_screen'];assert screen0['intra_component_flags']==screen0['unexpected_cross_component_flags']==0;previous=prev.get(r['product_group']);v={'group':r['product_group'],'set':r['benchmark_set'],'category':r['category'],'correct_views':r['front_correct'] and r['side_correct'],'automatic_correct_export':r['automatic_status']=='diagnostic_export' and r['automatic_front_correct'] and r['automatic_side_correct'],'guided':bool(r.get('declared_front')),'front_proxy':val,'v81_proxy':previous['front_proxy_iou'] if previous and previous['front_correct'] and previous['side_correct'] and r['front_correct'] and r['side_correct'] else None,'two_track_hypothesis':struct['temple_two_track_selected'],'bridge_stage1':struct['bridge_selected'],'bridge_stage2':bs.get('selected',False),'textures':ntex,'texture_names':list(meta['photo_texture_v82']),'vertices':sum(len(g.vertices) for g in sc.geometry.values()),'triangles':sum(len(g.faces) for g in sc.geometry.values()),'watertight_components':9,'sha256':sha(p),'fit_contract_anchor':True,'production_ready':False};out.append(v)
  tiles=[photo_tile(frontpath,tile),render(sc,j,buf,images,False,tile),photo_tile(sidepath,tile),render(sc,j,buf,images,True,tile)]
  for i,t in enumerate(tiles):mont.paste(t,(i*300,30+rr*162))
  draw.text((10,30+rr*162+137),f"{v['group']} | proxy {val:.3f} | textures {ntex} | {'correct view' if v['correct_views'] else 'QUARANTINE'} | {'guided' if v['guided'] else 'automatic'}",fill='black');rr+=1
 if rr:mont.crop((0,0,1200,30+rr*162)).save(root/'v82_report/mesh_comparison.jpg',quality=89)
 matched=[v for v in out if v['v81_proxy'] is not None];summary={'exports':len(out),'total_products':len(rows),'correct_view_exports':sum(v['correct_views'] for v in out),'automatic_correct_exports':sum(v['automatic_correct_export'] for v in out),'guided_exports':sum(v['guided'] for v in out),'two_track_hypotheses':sum(v['two_track_hypothesis'] for v in out),'verified_anatomical_identity':0,'bridge_stage1':sum(v['bridge_stage1'] for v in out),'bridge_stage2':sum(v['bridge_stage2'] for v in out),'textured_exports':sum(v['textures']>0 for v in out),'embedded_texture_count':sum(v['textures'] for v in out),'matched_v81':len(matched),'matched_v81_proxy':float(np.mean([v['v81_proxy'] for v in matched])) if matched else None,'matched_v82_proxy':float(np.mean([v['front_proxy'] for v in matched])) if matched else None,'all_proxy':float(np.mean([v['front_proxy'] for v in out])) if out else None,'results':out,'official_khronos_validator_run':False,'independent_physical_accuracy':False,'photorealism_verified':False};write(root/'v82_report/export_audit.json',summary);print({k:v for k,v in summary.items() if k!='results'});return summary
if __name__=='__main__':
 import sys;audit(sys.argv[1] if len(sys.argv)>1 else '.')
