from data import *
from polygons import make
from shutil import copyfile
import sys
base=Path(sys.argv[1])
for folder in ['photos','annotations','rgb']:
 (root/folder).mkdir(exist_ok=True)
for r in rows:
 k=r['id'];f=k+'.png';src=base/(k+'.jpg')
 assert hashlib.sha256(src.read_bytes()).hexdigest()==r['source_sha256']
 out=root/'photos'/src.name
 if src.resolve()!=out.resolve():copyfile(src,out)
 photo=cv2.imread(str(src));m=np.zeros(photo.shape[:2],np.uint8)
 cv2.imwrite(str(root/'rgb'/f),down(photo))
 if r['split']=='train':
  v=crop(m);v[:]=cv2.resize(cv2.imread(str(root/'y'/f),0),v.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
 else:
  m=make(int(k[-6:]))
  assert np.array_equal(m,cv2.imread(str(root/'blindpads'/f),0))
 assert m.shape==photo.shape[:2]
 cv2.imwrite(str(root/'annotations'/f),m)
