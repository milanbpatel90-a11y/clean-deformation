from prep import *
import base64,json
def overlay(x,m):
 z=x.copy();a=(m>0)&(m!=255);z[a]=z[a]*.32+[112,110,0];z[m==255]=[30,210,255]
 return z
def picture(z):
 return '<img loading="lazy" src="data:image/jpeg;base64,'+base64.b64encode(c.imencode('.jpg',z,[1,93])[1]).decode()+'">'
html="""<!doctype html><meta name=viewport content="width=device-width,initial-scale=1"><meta charset="utf-8"><title>Jigu | Folded-view evaluation</title>
<style>body{max-width:1150px;margin:auto;background:#f5f6f4;color:#173948;font:16px/1.5 system-ui;padding:18px}h1{margin:.3em 0}nav{background:#f5f6f4;position:sticky;top:0;padding:8px 0}select{font:inherit;padding:9px;border:1px solid #90a6a4;border-radius:6px}article{border-top:1px solid #cddad8;padding:18px 0}section{display:flex;gap:5px}img{width:100%;display:block}section div{flex:1;font-size:14px}b{color:#106758}small{letter-spacing:2px}@media(max-width:700px){section{display:grid;grid-template-columns:1fr 1fr}}</style>
<small>JIGU / NOSE PADS / V8</small><h1>Folded sunglasses</h1>
<p>Seven reused products · pooled IoU <b>41.34% V7 → 55.57% V8 with three views</b>. Only two had separate pads. Five external products had open temples and were evaluated separately using the single-image model.</p>
<p>Teal marks visible pads. Yellow marks ignored pixels. All references are AI annotations. A dash means neither mask contains pads. Cross-validation scores were used to select the threshold.</p>
<nav><select id="sel"><option value="test">7 reused test products</option><option value="open_front">5 new open-temple products</option><option value="val">5 validation products</option><option value="out_of_fold">38 training products · cross-validation</option><option value="">All 55</option></select></nav>"""
d=list(csv.DictReader(open(root/'results.csv')))
panels=[]
for r in d:
 if r['model']!='V8':continue
 k=r['id'];s=r['group'];ext=s=='open_front'
 def im(folder):return c.imread(str(root/folder/(k+'.png')),1 if folder=='rgb' else 0)
 def metric(m):
  v=next(z['iou'] for z in d if z['id']==k and z['model']==m)
  return f'{float(v):.1%}' if v else '–'
 if ext:
  x=c.imread(str(root/'external'/(k[3:]+'_rgb.png')));y=c.imread(str(root/'external'/(k[3:]+'_mask.png')),0)
 else:x=im('rgb');y=im('labels')
 pairs=[('Source',x),('AI reference',overlay(x,y))]
 if s in ['test','val']:
  pairs.append(('V7 · '+metric('V7'),overlay(x,c.resize(im('baseline'),(400,320),interpolation=0))))
  pairs.append(('V8 gated · '+metric('V8_with_gate'),overlay(x,im('combined'))))
  if y.any():
   panels.append(np.hstack([c.resize(z,(256,205)) for _,z in pairs]))
 pairs.append(('V8 single · '+metric('V8'),overlay(x,im('outputs'))))
 html+=f'<article data-group="{s}"><b>{k}</b> · {s.replace("_"," ")}<section>'+''.join('<div>'+label+picture(z)+'</div>' for label,z in pairs)+'</section></article>'
html+='<script>const sel=document.getElementById("sel");function show(){for(let x of document.querySelectorAll("article"))x.hidden=!!sel.value&&x.dataset.group!==sel.value;scrollTo(0,0)}sel.onchange=show;show()</script>'
(root.parent/'Jigu-V8-Review.html').write_text(html)
header=np.full((46,1024,3),248,np.uint8)
for i,t in enumerate(['Source','AI reference','V7','V8 with gate']):c.putText(header,t,(256*i+9,30),0,.68,(67,52,15),2,c.LINE_AA)
out=[header]
for title,a in zip(['976    /    76.36% to 74.62%','996    /    3.43% to 40.78%'],panels):
 strip=np.full((35,1024,3),248,np.uint8);c.putText(strip,title,(8,25),0,.56,(70,65,15),1,c.LINE_AA);out.extend([a,strip])
c.imwrite(str(root.parent/'Jigu-V8-Comparison.png'),np.vstack(out))
