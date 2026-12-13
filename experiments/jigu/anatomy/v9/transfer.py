from model import *
def prepare():
 rows2=[r for r in csv.DictReader(open(root/'index.csv')) if r['category']=='eyeglasses' and r['view']=='3' and r['split']!='train']
 assert len(set(x['product'] for x in rows+rows2))==113
 for r in rows2:
  k=r['id'];p=root.parent/'images'/(k+'.jpg')
  assert hashlib.sha256(p.read_bytes()).hexdigest()==r['source_sha256']
  a=c.imread(str(p));h,w=a.shape[:2]
  crop=c.resize(a[round(.30*h):round(.70*h),round(.375*w):round(.625*w)],(400,320),interpolation=c.INTER_AREA)
  c.imwrite(str(root/'transfer'/(k+'.png')),crop)
def test():
 ck=torch.load(root/'folded.pt',weights_only=True,map_location='cpu')
 (root/'transfer_outputs').mkdir(exist_ok=True)
 for f in sorted((root/'transfer').glob('*.png')):
  m=clean(infer(ck['models'],c.imread(str(f))),ck['threshold'])
  c.imwrite(str(root/'transfer_outputs'/f.name),m)
if __name__=='__main__':
 if '--prepare' in sys.argv:prepare()
 else:test()
