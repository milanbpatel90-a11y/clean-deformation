import bench83 as b
from v83 import *
from collections import defaultdict
import sys
root=Path(sys.argv[1]).resolve();b.setup(root);groups=defaultdict(list)
for r in csv.DictReader((root/'fresh83.csv').open()):
 p=root/'fresh83'/(r['image_id']+'.jpg');assert sha(p)==r['sha256'];r.update(path=str(p),set='new_archived');groups[r['product_group']].append(r)
for g,rs in groups.items():
 if (root/'v83_report'/g.replace('/','_')/'result.json').exists():continue
 b.run((g,rs))
