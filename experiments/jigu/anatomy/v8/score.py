from model import *
def evaluate():
 checkpoint=torch.load(root/'folded.pt',map_location='cpu',weights_only=True)
 def predict(im):
  return clean(infer(checkpoint['models'],im),checkpoint['threshold'])
 records=[];data={}
 gate={int(x['front'][5:11])+3:float(x['score']) for x in csv.DictReader(open(root/'sun_products.csv'))}
 (root/'combined').mkdir(exist_ok=True)
 def add(key,group,model,y,z):
  assert y.shape==z.shape==(320,400) and set(np.unique(y))<={0,1,255}
  a=y==1;b=(z>0)&(y!=255)
  I=int((a&b).sum());U=int((a|b).sum())
  records.append([key,group,model,int(a.sum()),int(b.sum()),I,U,I/U if U else ''])
  data.setdefault(group+'_'+model,[]).append((I,U,int(a.any()),int(b.any())))
 for r in rows:
  k=r['id'];y=read(k,'labels');p=read(k,'outputs')
  if r['split']!='train':
   assert np.array_equal(p,predict(read(k)))
   combined=p if gate[int(k[-6:])]>=.35 else p*0
   c.imwrite(str(root/'combined'/(k+'.png')),combined)
   add(k,r['split'],'V8_with_gate',y,combined)
   add(k,r['split'],'V7',y,c.resize(read(k,'baseline'),(400,320),interpolation=c.INTER_NEAREST))
  add(k,'out_of_fold' if r['split']=='train' else r['split'],'V8',y,p)
 for path in sorted((root/'external').glob('*_rgb.png')):
  k=path.stem.split('_')[0];x=c.imread(str(path));y=c.imread(str(path.with_name(k+'_mask.png')),0)
  z=predict(x);c.imwrite(str(root/'outputs'/('ext'+k+'.png')),z)
  add('ext'+k,'open_front','V8',y,z)
 totals={}
 for key,items in data.items():
  i,u,a,b=np.array(items).T
  totals[key]=dict(n=len(a),I=int(i.sum()),U=int(u.sum()),iou=float(i.sum()/u.sum()) if u.sum() else None,TP=int((a*b).sum()),FP=int(((1-a)*b).sum()),FN=int((a*(1-b)).sum()),TN=int(((1-a)*(1-b)).sum()))
 print(totals)
 with open(root/'results.csv','w') as f:
  w=csv.writer(f);w.writerow('id group model truth_area predicted_area intersection union iou'.split());w.writerows(records)
 (root/'metrics.json').write_text(json.dumps(totals,indent=2))
if __name__=='__main__':evaluate()
