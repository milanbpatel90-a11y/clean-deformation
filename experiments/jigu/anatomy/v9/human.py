from prep import *
import sys,base64,json
items={}
for d,group in [('rgb','folded sunglasses'),('transfer','folded eyeglasses'),('external','open sunglasses')]:
 for f in sorted((root/d).glob('*_rgb.png' if d=='external' else '*.png')):
  k='ext'+f.stem.split('_')[0] if d=='external' else f.stem
  items[k]=(group,f)
assert len(items)==118
def build():
 keys=sorted(items,key=lambda k:(k!='real_000604',hashlib.sha256(k.encode()).hexdigest()))
 pack=[[k,'data:image/png;base64,'+base64.b64encode(items[k][1].read_bytes()).decode()] for k in keys]
 (root.parent/'Jigu-V9-Blind-Review.html').write_text((root/'review.html').read_text().replace('/*PHOTOS*/',json.dumps(pack)))
def evaluate(path,dest):
 records=json.load(open(path))
 assert records['schema']=='jigu9-400x320'
 dest=Path(dest);dest.mkdir()
 splits={r['id']:r['split'] for r in csv.DictReader(open(root/'index.csv'))}
 results=[]
 for k,entry in records['records'].items():
  group,_=items[k];action=entry['decision']
  assert action in ('unsure','outline','absent')
  m=np.zeros(128000,np.uint8)
  for a,b in entry['runs']:
   assert 0<=a<a+b<=len(m)
   m[a:a+b]=1
  assert bool(m.any())==(action=='outline')
  m=m.reshape(320,400)
  if action=='unsure':m[:]=255
  c.imwrite(str(dest/(k+'.png')),m)
  if action=='unsure':continue
  split=splits.get(k,'external')
  folder='transfer_outputs' if group=='folded eyeglasses' else ('combined' if group=='folded sunglasses' and split!='train' else 'outputs')
  out=c.imread(str(root/folder/(k+'.png')),0)
  y=m==1;p=out>0;I=int((y&p).sum());U=int((y|p).sum())
  results.append([k,group,split,action,folder,I,U,I/U if U else 'correct absence'])
 with open(dest/'review_scores.csv','w') as f:
  w=csv.writer(f);w.writerow('id category split decision model_output intersection union iou_or_status'.split());w.writerows(results)
if __name__=='__main__':
 if len(sys.argv)==1:build()
 else:evaluate(sys.argv[1],sys.argv[2])
