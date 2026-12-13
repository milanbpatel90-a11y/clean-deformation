from benchmark import *
def front(base,score,limit):
 return base.copy() if score>=limit else np.zeros_like(base)
if __name__=='__main__':
 cfg=json.loads((R/'settings.json').read_text())
 out=R/'sunglasses';out.mkdir(exist_ok=True)
 base=R.parent/'v5'
 records=[];totals={};updated=[]
 for r in Q:
  if r['category']!='sunglasses' or r['view']!='1':continue
  i=int(r['id'][-6:]);g,m=run(models,ims(i),cfg)
  for j,a in enumerate(m):
   if r['split']=='test':assert np.array_equal(a,c.imread(str(R/'candidate'/name(i+j)),0))
   c.imwrite(str(out/name(i+j)),a)
  orig=c.imread(str(base/'proposals'/name(i-1)),0)
  pred=front(orig,g,cfg['gate'])
  c.imwrite(str(out/name(i-1)),pred)
  records.append([name(i-1),r['split'],round(g,5),int((orig>0).sum()),int((pred>0).sum()),*[int((x>0).sum()) for x in m]])
  if r['split']=='test':
   ref=c.imread(str(base/'blindpads'/name(i-1)),0)
   for ver,z in [('V5',orig),('V7',pred)]:
    inter=int(((z==ref)&(ref>0)&(ref!=255)).sum());union=int((z>0).sum()+(ref>0).sum()-inter)
    totals.setdefault(ver,[]).append([inter,union,int(z.any() and ref.any()),int(z.any() and not ref.any()),int(not z.any() and ref.any())])
 with open(R/'sun_products.csv','w') as f:
  w=csv.writer(f);w.writerow('front split score old_front_native new_front_native angle_crop side_crop folded_crop'.split());w.writerows(records)
 print(len(records),{k:score(v) for k,v in totals.items()})
 (R/'front_metrics.json').write_text(json.dumps({k:score(v) for k,v in totals.items()},indent=2))
