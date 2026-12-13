from predict import *
import collections
model=Segmenter()
photos=root/'photos'
dest=root/'fused';dest.mkdir(exist_ok=True)
items=[]
notes={r['id']:r for r in csv.DictReader(open(root/'blindpads/notes.csv'))}
for r in rows:
 k=r['id'];f=k+'.png'
 photo=cv2.imread(str(photos/(k+'.jpg')))
 if not items:
  try:model.segment(photo)
  except ValueError:pass
  else:raise AssertionError('Missing explicit front gate')
 z=model.segment(photo,confirmed_front=True)['indexed']
 p=cv2.imread(str(root/'proposals'/f),0)
 y=cv2.imread(str(root/'annotations'/f),0)
 assert z.max()<=11 and p.shape==z.shape==y.shape==photo.shape[:2]
 assert np.array_equal(np.where(z>=10,z,0),p)
 assert not (p[:,:p.shape[1]//2]==10).any() and not (p[:,p.shape[1]//2:]==11).any()
 assert cv2.imwrite(str(dest/f),z)
 items.append([k,r['split'],r['category'],r['flags'],notes.get(k,{}).get('notes',''),int((y==10).sum()),int((y==11).sum()),int((p==10).sum()),int((p==11).sum()),'REVIEW_REQUIRED'])
with open(root/'manifest.csv','w') as f:
 w=csv.writer(f);w.writerow('id split category original_flags independent_notes label_left label_right predicted_left predicted_right status'.split());w.writerows(items)
print('Verified',len(items),'full-resolution outputs')
