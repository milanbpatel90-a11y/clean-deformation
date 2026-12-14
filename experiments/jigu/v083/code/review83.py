"""Prepare a review-only semantic dataset. No proposal is automatically approved."""
from v83 import *
from collections import defaultdict,Counter
import base64,random,shutil

def prepare(root):
 root=Path(root);out=root/'review83';out.mkdir(exist_ok=True);rows=[];groups=defaultdict(list)
 for fn,folder in [('verified.csv','fresh'),('additional.csv','additional'),('novel.csv','novel'),('fresh83.csv','fresh83')]:
  for r in csv.DictReader((root/fn).open()):
   p=root/folder/(r['image_id']+'.jpg');assert sha(p)==r['sha256'];groups[r['product_group']].append((r,p,folder))
 dev=sorted(k for k,g in groups.items() if g[0][2]!='fresh83');val=set()
 for cat in ['eyeglasses','sunglasses']:
  ids=[k for k in dev if groups[k][0][0]['category']==cat];random.Random(8301).shuffle(ids);val.update(ids[:max(1,round(len(ids)*.23))])
 for group,items in sorted(groups.items()):
  split='test' if items[0][2]=='fresh83' else 'val' if group in val else 'train'
  d=root/'v82_report'/group.replace('/','_');r82=json.loads((d/'report.json').read_text()) if (d/'report.json').exists() else {};v83d=root/'v83_report'/group.replace('/','_');r83=json.loads((v83d/'result.json').read_text()) if (v83d/'result.json').exists() else {};selected=root/r83['file'] if r83.get('file') and r83.get('selected_correct') else None
  for r,p,folder in sorted(items,key=lambda q:q[0]['view_index']):
   id=r['image_id'];im=load(p);h,w=im.shape[:2];m=np.full((h,w),255,np.uint8);source='no component proposal; manual review required';hint=np.zeros((h,w),np.uint8)
   try:
    fg,dist,b=foreground(im);x0,y0,x1,y1=b;pad=max(4,int(.02*max(w,h)));m[:max(0,y0-pad)]=0;m[min(h,y1+pad):]=0;m[:,:max(0,x0-pad)]=0;m[:,min(w,x1+pad):]=0
   except ValueError:pass
   # Never transfer anatomical labels from an unresolved side view. Only exact front catalog view.
   candidate=d/'front_component_labels.png';rep=r82
   if selected and r83['front']==p.name:candidate=selected.parent/'front_component_labels.png';rep={'front':r83['front']}
   if (v83d/'guided_thick'/'report.json').exists():
    guided=json.loads((v83d/'guided_thick'/'report.json').read_text())
    if guided.get('status')=='diagnostic_export' and guided.get('front')==p.name: candidate=v83d/'guided_thick'/'front_component_labels.png';rep=guided
   if r['view_index']=='0' and rep.get('front')==p.name and candidate.exists():
    old=cv2.imread(str(candidate),0)
    if old is not None and old.shape==m.shape:
     # Image-left = wearer's right in unmirrored true front. Source model names unverified; this mapping is a review proposal only.
     for a,b in {1:2,2:1,3:4,4:3,5:5,6:9,7:8}.items():m[old==a]=b
     source='V8.2/V8.3 projected geometry proposal; not human-verified'
   for md in ['cached_masks','ai_masks']:
    q=root/md/(id+'.png')
    if q.exists():
     a=cv2.imread(str(q),0);prov=r82.get('AI_observations',{}).get(p.name) or r83.get('AI_observations',{}).get(p.name)
     if a is not None and a.shape==m.shape and prov and prov.get('input_sha256')==sha(p) and prov.get('mask_sha256')==sha(q):hint=a;break
   # Separate binary teacher hint; never map it to anatomical side automatically.
   for name,arr in [('images',im),('proposals',m),('hints',hint)]:
    dst=out/name;dst.mkdir(exist_ok=True);ext='.jpg' if name=='images' else '.png';cv2.imwrite(str(dst/(id+ext)),arr,[cv2.IMWRITE_JPEG_QUALITY,93] if ext=='.jpg' else [])
   rows.append({'id':id,'group':group,'category':r['category'],'view':r['view_index'],'split':split,'source_sha256':sha(p),'review_image_sha256':sha(out/'images'/(id+'.jpg')),'width':w,'height':h,'proposal_source':source,'proposal_sha256':sha(out/'proposals'/(id+'.png')),'hint_sha256':sha(out/'hints'/(id+'.png')),'status':'pending_review'})
 write(out/'manifest.json',{'schema':'jigu.v83-review/1','names':NAMES,'ignore':255,'rows':rows});print('review',len(rows),Counter(r['split'] for r in rows),sum(r['proposal_source'].startswith('V8') for r in rows));return rows
if __name__=='__main__':prepare(Path(__file__).resolve().parents[1])
