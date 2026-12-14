from predict import *
from network import Jigu
import sys
assert len({r['product'] for r in rows})==len({r['source_sha256'] for r in rows})==len(rows)==250
def load(epoch):
 net=Jigu()
 net.load_state_dict(torch.load(root/f'epoch{epoch}.pt',weights_only=True,map_location='cpu'))
 return net.eval()
def inputs(group):
 return torch.cat([tensor(cv2.imread(str(root/'rgb'/(r['id']+'.png')))) for r in group])
def refs(group):
 return [crop(cv2.imread(str(root/'blindpads'/(r['id']+'.png')),0)).copy() for r in group]
def score(group,labels,p):
 records=[]
 for r,ref,z in zip(group,labels,p):
  y=cv2.resize(z,ref.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
  y[ref==255]=0
  item=dict(id=r['id'],category=r['category'],split=r['split'],reference=int(((ref==10)|(ref==11)).any()),predicted=int(y.any()))
  for i in (10,11):
   a,b=ref==i,y==i
   item.update({f'inter{i}':int((a&b).sum()),f'truth{i}':int(a.sum()),f'pred{i}':int(b.sum())})
  records.append(item)
 return records
def aggregate(records):
 result=dict(n=len(records))
 for k,x,y in [('TP',1,1),('FP',0,1),('TN',0,0),('FN',1,0)]:
  result[k]=sum(r['reference']==x and r['predicted']==y for r in records)
 for name,sides in [('left',[10]),('right',[11]),('both',[10,11])]:
  i,a,b=[sum(r[k+str(side)] for r in records for side in sides) for k in ('inter','truth','pred')]
  if a+b:result[name]=dict(iou=i/(a+b-i),dice=2*i/(a+b),precision=i/max(b,1),recall=i/max(a,1))
 return result
def weights(ref):
 # Count native reference pixels mapped to each output cell for exact IoU.
 idx=cv2.resize(np.arange(128*160,dtype=np.int32).reshape(128,160),ref.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
 return np.stack([np.bincount(idx[mask],minlength=128*160).reshape(128,160) for mask in [ref!=255,ref==10,ref==11]])
def fast_score(w,z):
 out=[]
 for (valid,left,right),pred in zip(w,z):
  item=dict(reference=int(bool(left.any() or right.any())),predicted=int(pred.any()))
  for i,a in [(10,left),(11,right)]:
   item.update({f'inter{i}':int(a[pred==i].sum()),f'truth{i}':int(a.sum()),f'pred{i}':int(valid[pred==i].sum())})
  out.append(item)
 return out
def tune(epochs):
 val=[r for r in rows if r['split']=='val'];x=inputs(val);y=refs(val);w=list(map(weights,y));options=[]
 for epoch in epochs:
  p=probs(load(epoch),x)
  for t,barrier in __import__("itertools").product([.3,.45,.6,.75,.9],[0,85,125]):
   stats=aggregate(fast_score(w,[decode(z,t,v,barrier) for z,v in zip(p,x.permute(0,2,3,1).numpy())]))
   options.append((stats['both']['iou'],epoch,t,barrier,stats))
  print(epoch,max(options)[0:3],flush=True)
 iou,ep,t,barrier,stats=max(options)
 return dict(epoch=ep,threshold=t,barrier=barrier,validation=stats,grid=options)
if __name__=='__main__':
 result=tune(list(map(int,sys.argv[1:])))
 if 'FINAL' in __import__('os').environ:
  net=load(result['epoch'])
  jit=torch.jit.trace(net,inputs(rows[:1]))
  jit.save(str(root/'pads.torchscript'))
  pred=root/'proposals';pred.mkdir(exist_ok=True)
  allrecords=[]
  for split in ['val','test','train']:
   group=[r for r in rows if r['split']==split]
   x=inputs(group);p=np.concatenate([probs(jit,b) for b in x.split(12)])
   masks=[decode(z,result['threshold'],v,result['barrier']) for z,v in zip(p,x.permute(0,2,3,1).numpy())]
   for r,m in zip(group,masks):
    full=np.zeros((int(r['height']),int(r['width'])),np.uint8)
    area=crop(full);area[:]=cv2.resize(m,area.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
    cv2.imwrite(str(pred/(r['id']+'.png')),full)
   if split=='train':continue
   records=score(group,refs(group),masks)
   allrecords.extend(records)
   result[split]=aggregate(records)
   for cat in ['eyeglasses','sunglasses']:
    result[split+'_'+cat]=aggregate([r for r in records if r['category']==cat])
   print(split,result[split])
  assert result["val"]==result["validation"]
  (root/'metrics.json').write_text(json.dumps(result,indent=2))
  with open(root/'scores.csv','w') as f:
   w=csv.DictWriter(f,fieldnames=allrecords[0]);w.writeheader();w.writerows(allrecords)
