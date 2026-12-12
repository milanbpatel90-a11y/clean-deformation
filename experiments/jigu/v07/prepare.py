from pathlib import Path
import zipfile,csv,io,collections,random,hashlib,shutil,json
from PIL import Image
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from engine import features,route,sha,dump,read,VIEWS
base=Path('/mnt/data'); work=base/'v7_work';out=work/'package';out.mkdir(exist_ok=True); ev=base/'v63_eval';z=zipfile.ZipFile(next(base.glob('*062809*.zip')));names=set(z.namelist());manifest=next(n for n in names if n.endswith('/manifest.csv'));prefix=manifest[:-len('manifest.csv')];rs=list(csv.DictReader(io.TextIOWrapper(z.open(manifest))));old=read(ev/'data/inputs.csv');held=read(ev/'data/benchmark/review.csv');oldtrain={r['product_group'] for r in old if r['split']=='train'};proxy={r['product_group'] for r in old if r['split']=='proxy_val'};testgroups={r['product_group'] for r in rs if r['split']!='train'};alltesthash={r['sha256'] for r in rs if r['split']!='train'};groups=collections.defaultdict(list)
for r in rs:
 if r['split']=='train' and prefix+r['local_image'] in names and r['product_group'] not in testgroups and r['sha256'] not in alltesthash:groups[r['product_group']].append(r)
complete={k:g for k,g in groups.items() if len(g)==4 and {r['view_index'] for r in g}==set('0123')};cal=set(proxy);rng=random.Random(71)
for c in ['eyeglasses','sunglasses']:
 eligible=sorted(k for k,g in complete.items() if g[0]['category']==c and k not in oldtrain|cal)
 cal.update(rng.sample(eligible,10-sum(complete[k][0]['category']==c for k in cal)))
train=set(complete)-cal; assert not train&cal
# Deduplicate exact content across splits; fail if unexpected collision.
assert not {r['sha256'] for k in train for r in complete[k]} & {r['sha256'] for k in cal for r in complete[k]}
X=[];Y=[];T=[];labels=[];records=[]
for k in sorted(complete):
 for r in sorted(complete[k],key=lambda r:r['view_index']):
  raw=z.read(prefix+r['local_image']);assert hashlib.sha256(raw).hexdigest()==r['sha256'];rgb=np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'));v=features(rgb);row=dict(image_id=r['image_id'],product_group=k,category=r['category'],view_index=r['view_index'],image_sha256=r['sha256'],split='train' if k in train else 'router_validation');records.append(row)
  if k in train:X.append(v);Y.append(int(r['view_index']))
  else:T.append((rgb if k in proxy else None,v,row));labels.append(int(r['view_index']))
sc=StandardScaler().fit(X);clf=LogisticRegression(C=.05,max_iter=1000,random_state=71).fit(sc.transform(X),Y);assert list(clf.classes_)==[0,1,2,3];weights=dict(mean=sc.mean_,scale=sc.scale_,coef=clf.coef_,intercept=clf.intercept_);np.savez_compressed(out/'view_router.npz',**weights)
# Evaluate all router-validation images with actual domain gate.
results=[]
for k in sorted(cal):
 for r in sorted(complete[k],key=lambda r:r['view_index']):
  raw=z.read(prefix+r['local_image']);rgb=np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'));p=route(rgb,weights);results.append(dict(image_id=r['image_id'],category=r['category'],product_group=k,expected=VIEWS[int(r['view_index'])],**p))
summary={'train_images':len(X),'train_groups':len(train),'validation_images':len(results),'validation_groups':len(cal),'classified':sum(r['view']!='unknown' for r in results),'correct':sum(r['view']==r['expected'] for r in results),'abstained':sum(r['view']=='unknown' for r in results),'by_view':{v:{'total':sum(r['expected']==v for r in results),'correct':sum(r['expected']==r['view']==v for r in results),'abstain':sum(r['expected']==v and r['view']=='unknown' for r in results)} for v in VIEWS},'label_basis':'catalog indices; visual spot-check 40 images, not exhaustive pose GT'};dump(out/'router_validation.json',{'summary':summary,'rows':results});print(summary,flush=True)
# Package all four views of existing 8 proxy products and retrospective 40 reference images. Fresh test pool not copied or scored.
rows=[]; (out/'images').mkdir(exist_ok=True);(out/'teachers').mkdir(exist_ok=True);(out/'reference_masks').mkdir(exist_ok=True)
for k in sorted(proxy):
 for r in sorted(complete[k],key=lambda r:r['view_index']):
  i=r['image_id'];p=out/'images'/f'{i}.jpg';p.write_bytes(z.read(prefix+r['local_image']));row=dict(image_id=i,image=str(p.relative_to(out)),image_sha256=sha(p),product_group=k,category=r['category'],catalog_view=VIEWS[int(r['view_index'])],split='geometry_dev',reference='',reference_sha256='');rows.append(row);folder=ev/'data/teachers'/i
  if folder.is_dir():
   for f in folder.glob('gd_*.png'):
    target=out/'teachers'/i/f.name;target.parent.mkdir(exist_ok=True);shutil.copy2(f,target)
for r in held:
 i=r['image_id'];p=out/'images'/f'{i}.jpg';shutil.copy2(ev/'data/benchmark'/r['image'],p);assert sha(p)==r['image_sha256'];m=out/'reference_masks'/f'{i}.png';shutil.copy2(ev/'evaluation/reference_masks'/f'{i}.png',m);rows.append(dict(image_id=i,image=str(p.relative_to(out)),image_sha256=sha(p),product_group=r['product_group'],category=r['category'],catalog_view=VIEWS[int(r['view_index'])],split='retrospective_40',reference=str(m.relative_to(out)),reference_sha256=sha(m)))
def write(p,rows):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
write(out/'view_training_manifest.csv',records);write(out/'pilot.csv',rows);fresh=[r for r in rs if r['split']=='test' and r['product_group'] not in {x['product_group'] for x in held} and r['product_group'] not in train|cal|oldtrain and prefix+r['local_image'] in names and r['sha256'] not in {x['image_sha256'] for x in records+rows}];write(out/'fresh_reserved_manifest.csv',[{k:r[k] for k in ['image_id','product_group','category','view_index','sha256','local_image']} for r in fresh]);print('fresh reserve',len(fresh),len({r['product_group'] for r in fresh}),collections.Counter(r['category'] for r in fresh));shutil.copy2(ev/'run/best.pt',out/'v63_best.pt');shutil.copy2(ev/'run/training62.csv',out/'v63_training_manifest.csv');shutil.copy2(ev/'evaluation/benchmark_summary.json',out/'previous_benchmark.json');shutil.copy2(ev/'evaluation/annotation_qc.json',out/'reference_qc.json');dump(out/'provenance.json',{'v63_checkpoint_sha256':sha(out/'v63_best.pt'),'view_router_sha256':sha(out/'view_router.npz'),'pilot_sha256':sha(out/'pilot.csv'),'cached_teachers':{str(p.relative_to(out)):sha(p) for p in (out/'teachers').rglob('*.png')},'fresh_reserved_images':len(fresh),'fresh_reserved_groups':len({r['product_group'] for r in fresh})})
