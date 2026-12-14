"""Optional expansion from already-present recovered dataset. No new downloads."""
from pathlib import Path
import pandas as pd
import json
import hybrid_v4 as v4
import hybrid_v5 as v5

def select_sunglasses(root,products=20):
    root=Path(root);m=pd.read_csv(root/'manifest.csv',dtype=str,keep_default_na=False)
    for old,new in [('local_image','image'),('product_group','product_id')]:
        if new not in m and old in m:m=m.rename(columns={old:new})
    required={'image','source_path','product_id','category','split','sha256'}
    if not required<=set(m):raise ValueError('missing fields '+str(required-set(m)))
    if m.image.duplicated().any():raise ValueError('duplicate manifest paths')
    splits=m.groupby('product_id').split.nunique();bad=set(splits[splits>1].index);dup=set(m.loc[m.sha256.duplicated(False),'sha256'])
    safe=m.loc[m.category.eq('sunglasses') & m.split.eq('train') & ~m.product_id.isin(bad) & ~m.sha256.isin(dup) & m.product_id.ne('') & m.sha256.ne('')].copy()
    present=[]
    for r in safe.itertuples():
        p=Path(r.image);present.append(not p.is_absolute() and '..' not in p.parts and str(p).startswith('images/train/') and (root/p).is_file() and v5.sha(root/p)==r.sha256.lower())
    eligible=safe.loc[present].copy();sel,report=v4.select_pilot(eligible,products=products);report.update(safe_sunglasses_train_records=len(safe),available_hash_verified=len(eligible),target_products=products,missing_or_hash_mismatch=len(safe)-len(eligible));return sel,report
