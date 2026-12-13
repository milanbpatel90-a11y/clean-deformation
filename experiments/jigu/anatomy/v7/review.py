from fix import *
import base64
def panel(im,m):
 o=im.copy()
 for id,col in [(1,[0,154,255]),(10,[186,34,230]),(11,[218,149,0]),(255,[0,225,255])]:
  a=m==id;o[a]=o[a]*.36+np.array(col)*.64
 return o
def encode(x):return '<img src="data:image/png;base64,'+base64.b64encode(c.imencode('.png',x)[1]).decode()+'">'
def get(d,i):return c.imread(str(R/d/name(i)),0)
main='''<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Jigu · 102 corrections</title>
<style>body{max-width:1020px;margin:3vw auto;font:16px system-ui;color:#14383b;background:#f6f7f4;padding:0 12px}button,select,input{background:#fff;border:1px solid #bdd1c8;font:inherit;padding:8px;border-radius:6px;margin:3px 0}nav{position:sticky;top:0;background:#f6f7f4;padding:10px 0}article{padding:15px 0;border-top:1px solid #ccd5ce}section{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-top:10px}img{width:100%;display:block}small{color:#51665b}@media(max-width:600px){section{grid-template-columns:1fr 1fr}}</style>
<small>JIGU / NOSE PADS · 07</small><h1>102 corrections and sunglasses benchmark</h1>
<p>AI review only. Pink and blue mark wearer left and right. Orange marks unresolved side or binary reference. Yellow marks ignored pixels. A solid yellow panel indicates a previous hold.</p>
<nav><select id="choose"><option value="fixed">All 102 corrections</option><option value="HOLD">9 holds</option><option value="DISAGREE">93 disagreements</option><option value="test">21 sunglasses tests</option></select> <input id="query" size="10" placeholder="Image ID"> <span id="count"></span></nav>'''
def entry(k,group,note,labels,images):
 return f'<article data-group="{group}" data-id="{k}"><b>{k}</b> · {note}<section>'+''.join('<div>'+a+encode(b)+'</div>' for a,b in zip(labels,images))+'</section></article>'
q=list(csv.DictReader(open(R/'corrections.csv')))
for r in sorted(q,key=lambda x:(x['previous_status']!='HOLD',x['corrected_area']=='0')):
 k=r['id'];i=int(k[-6:]);im=read('crops',i)
 main+=entry(k,'fixed '+r['previous_status'],' · '.join([r['previous_status'],r['decision'],r['note']]),['Original','V6 draft','V6 prediction','Corrected draft'],[im]+[panel(im,a) for a in (get('before',i),read('predictions',i),get('fixed',i))])
tiles=[]
for f in sorted((R/'reference').glob('*.png')):
 i=int(f.stem[-6:]);im=read('crops',i);imgs=[im]+[panel(im,get(d,i)) for d in ['reference','baseline','candidate']]
 main+=entry(f.stem,'test','Sunglasses test',['Original','Independent AI','V6 prediction','V7 prediction'],imgs)
 if get('reference',i).any():
  t=np.hstack(imgs);t[:17,:45]=255;c.putText(t,str(i),(2,14),0,.5,(34,54,40),1,c.LINE_AA);tiles.append(t)
main+='''<script>
const choose=document.querySelector('#choose'),query=document.querySelector('#query');function refresh(){let n=0;for(const a of document.querySelectorAll('article')){a.hidden=!a.dataset.group.includes(choose.value)||!a.dataset.id.includes(query.value);if(!a.hidden)n++}document.querySelector('#count').textContent=n+' photos';scrollTo(0,0)}choose.onchange=query.oninput=refresh;refresh()</script>'''
(R.parent/'Jigu-V7-Review.html').write_text(main)
header=np.full((42,800,3),247,np.uint8)
for j,t in enumerate(['Source','Independent AI','V6 prediction','V7 prediction']):c.putText(header,t,(j*200+8,28),0,.57,(60,58,25),1,c.LINE_AA)
c.imwrite(str(R.parent/'Jigu-V7-Sunglasses.png'),np.vstack([header]+tiles))
