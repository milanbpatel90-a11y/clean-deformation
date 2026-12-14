from core import *
import sys,json
if __name__=='__main__':
 src,view,dest=sys.argv[1:]
 v={'angled':1,'side':2,'folded':3}[view]
 im=c.imread(src)
 if im is None or abs(im.shape[1]/im.shape[0]-2)>.05 or not dest.endswith('.png'):raise ValueError('Use a confirmed centered catalog 2:1 photo and PNG output')
 x=c.resize(roi(im,v),(200,160),interpolation=c.INTER_AREA)
 t=json.loads((root/'metrics.json').read_text())['thresholds'][str(v)]
 y=decode(predict(c.ml.RTrees_load(str(root/'pads.xml.gz')),x,v),t,v)
 out=np.zeros(im.shape[:2],np.uint8);region=roi(out,v);region[:]=c.resize(y,region.shape[1::-1],interpolation=c.INTER_NEAREST_EXACT)
 with open(dest,'xb') as f:f.write(c.imencode('.png',out)[1])
