from pathlib import Path
import csv,json,zipfile,io,shutil,hashlib
import numpy as np
from PIL import Image
from temple_model import digest,read_csv
from correction_model import check_data
BASE=Path('/mnt/data')
def write_csv(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def build(out):
    out=Path(out);shutil.copytree(BASE/'v61_work/data61',out); rows=check_data(out)
    with zipfile.ZipFile(BASE/'temple_v61_run_20261203_190506_962962_report.zip') as z:
        assert z.testzip() is None
        (out/'baseline/v61_best.pt').write_bytes(z.read('best.pt'))
        assert z.read('dataset_training.csv')==(out/'training.csv').read_bytes()
        for n in z.namelist():
            if n.endswith('_v61.png'):(out/'baseline'/Path(n).name).write_bytes(z.read(n))
    with zipfile.ZipFile(BASE/'eyewear_segmentation_1000_aiqa-20261203T062809Z-1-001.zip') as z:
        prefix=next(n for n in z.namelist() if n.endswith('/manifest.csv')).rsplit('/',1)[0]+'/'
        manifest=list(csv.DictReader(io.StringIO(z.read(prefix+'manifest.csv').decode())))
        train_groups={r['product_group'] for r in rows if r['split']=='train'}
        known={r['image_id'] for r in rows}; allhash={r['image_sha256'] for r in rows+read_csv(out/'benchmark/review.csv')}
        for r in manifest:
            if r['split']!='train' or r['view_index']!='0' or r['product_group'] not in train_groups or r['image_id'] in known:continue
            n=prefix+r['local_image'];assert n in z.namelist(); b=z.read(n);assert hashlib.sha256(b).hexdigest()==r['sha256'] and r['sha256'] not in allhash;allhash.add(r['sha256'])
            dest='images/'+r['image_id']+'.jpg';(out/dest).write_bytes(b)
            rows.append(dict(image_id=r['image_id'],image=dest,target='',source_image=r['local_image'],image_sha256=r['sha256'],target_sha256='',product_group=r['product_group'],category=r['category'],view_index=r['view_index'],split='train',instances='0',positive_pixels='0',weak_negative_pixels='0',unknown_pixels='0',hard_negative_pixels='0',hard_negative_evidence='front_negative_only_candidate'))
        refs={}
        for fold in ['eye','sun']:
            d=BASE/'v61_work'/fold; coco=json.loads((d/'screened_neutral_coco_rle.json').read_text()); ims={x['file_name']:x for x in coco['images']}
            for o in json.loads((d/'candidate_index.json').read_text()):refs.setdefault(o['image'],[]).append((d,o,ims[o['image']]))
        evidence=[]
        for r in rows:
            folder=out/'teachers'/r['image_id'];folder.mkdir(parents=True)
            im=Image.open(out/r['image']);shape=(im.height,im.width)
            unions={}
            for d,o,im in refs.get(r['source_image'],[]):
                assert im['sha256']==r['image_sha256'] and o['product_group']==r['product_group'];p=d/o['mask_file'];assert digest(p)==o['mask_sha256'];m=np.asarray(Image.open(p).convert('L'))>127;assert m.shape==shape
                kind=o['neutral_class'];unions[kind]=unions.get(kind,np.zeros(shape,bool))|m
            for k,m in unions.items():Image.fromarray(m.astype('uint8')*255).save(folder/f'v5_{k}.png')
            for k in ['frames','legs','lenses']:
                n=prefix+'draft_masks/'+r['image_id']+'/'+k+'.png'
                if n in z.namelist():
                    b=z.read(n);im=Image.open(io.BytesIO(b));assert im.size==shape[::-1];(folder/f'gd_{k}.png').write_bytes(b)
            for p in folder.glob('*.png'):evidence.append(dict(image_id=r['image_id'],file=str(p.relative_to(out)),sha256=digest(p),image_sha256=r['image_sha256']))
    write_csv(out/'inputs.csv',rows);write_csv(out/'cached_teacher_hashes.csv',evidence)
    (out/'v62_inputs_summary.json').write_text(json.dumps({'original_rows':77,'added_front_candidates':len(rows)-77,'total_rows':len(rows),'cached_teacher_files':len(evidence),'cached_complete_gd_images':sum(all((out/'teachers'/r['image_id']/f'gd_{k}.png').exists() for k in ['frames','legs','lenses']) for r in rows),'baseline_v61_sha256':digest(out/'baseline/v61_best.pt'),'inputs_sha256':digest(out/'inputs.csv'),'reviewed_reference_masks':0},indent=2));print((out/'v62_inputs_summary.json').read_text())
if __name__=='__main__':build(Path(__file__).parent/'data62')
