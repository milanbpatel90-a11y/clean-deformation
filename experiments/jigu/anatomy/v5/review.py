from data import *
import json,base64
metrics=json.loads((root/'metrics.json').read_text())
notes={r['id']:r for r in csv.DictReader(open(root/'blindpads/notes.csv'))}
def encode(im):
 return 'data:image/png;base64,'+base64.b64encode(cv2.imencode('.png',im)[1]).decode()
def overlay(im,m):
 out=im.copy()
 for label,color in [(10,[190,40,220]),(11,[206,149,0]),(255,[15,210,250])]:
  out[m==label]=.32*im[m==label]+.68*np.array(color)
 return out
items=[]
for r in rows:
 k=r['id'];f=k+'.png';n=notes.get(k,{})
 im=cv2.imread(str(root/'rgb'/f))
 def shrink(d):return cv2.resize(crop(cv2.imread(str(root/d/f),0)),(160,128),interpolation=cv2.INTER_NEAREST_EXACT)
 ref=shrink('blindpads') if n else cv2.imread(str(root/'y'/f),0)
 pred=shrink('proposals')
 a=np.isin(ref,[10,11]);b=(pred>0)&(ref!=255)
 union=(a|b).sum()
 iou=int(round(100*((ref==pred)&a).sum()/union)) if union else -1
 items.append(dict(id=k,split=r['split'],category=r['category'],flags=' · '.join(filter(None,[r['flags'],n.get('notes'),('excluded from training' if (ref==255).all() else '')])),iou=iou,positive=bool(a.any()),detected=bool(b.any()),images=[encode(im),encode(overlay(im,ref)),encode(overlay(im,pred))]))
s=metrics['test']
page="""<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1"><meta charset="utf-8"><title>Jigu | Nose-pad review</title>
<style>body{background:#f6f6f2;color:#132f37;margin:4vw auto;width:92%;max-width:1080px;font:16px/1.45 system-ui}h1{letter-spacing:-1px;margin:0}header{font-weight:700;color:#277268;letter-spacing:2px;font-size:13px}button,select,input{font:inherit;padding:9px;border:1px solid #abcdcb;border-radius:7px;background:white;color:inherit;margin:4px 0}button{background:#153f45;color:white;cursor:pointer}article{border-top:1px solid #c3ccca;padding:16px 0}section{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}img{width:100%;border-radius:6px;display:block}small{display:block;margin:7px 0}nav{position:sticky;top:0;background:#f6f6f2;padding:6px 0}strong{color:#863519}input{width:8em}@media(max-width:570px){section{font-size:11px}body{font-size:14px}}</style>
<header>JIGU &nbsp; / &nbsp; MODEL REVIEW &nbsp; 05</header><h1>Front-view nose pads</h1>
<p>TESTSUMMARY</p><p><b style="color:#b52394">Pink · wearer’s left</b> &nbsp; <b style="color:#047993">Blue · wearer’s right</b> &nbsp; Yellow · ignored during training</p>
<p>All references are AI drafts. Validation and test contours were traced separately from the training labels. The preview uses 160 × 128 crops. The benchmark uses original image dimensions.</p>
<nav><select id="split"><option value="test">Test</option><option value="val">Validation</option><option value="train">Training</option><option value="">All 250</option></select> <select id="filter"><option value="">All cases</option><option value="issue">Misses and false alarms</option><option value="pos">Visible pads</option><option value="flag">Review flags</option></select> <input id="query" placeholder="Find ID"> <button id="next">Next ↓</button> <span id="count"></span></nav>
<main></main><script>const db=DATASET,el=id=>document.getElementById(id);function draw(){
let a=db.filter(o=>(!el('split').value||o.split===el('split').value)&&o.id.includes(el('query').value)&&({'':true,issue:o.positive!==o.detected,pos:o.positive,flag:!!o.flags}[el('filter').value])).sort((a,b)=>(a.iou<0?101:a.iou)-(b.iou<0?101:b.iou));
el('count').textContent=a.length+' photos';document.querySelector('main').innerHTML=a.map(o=>`<article><b>${o.id}</b> · ${o.category} · ${o.split} <strong>${o.positive!==o.detected?(o.positive?'Missed':'False alarm'):''}</strong><section>${o.images.map((src,i)=>'<div>'+['Source',o.split==='train'?'Training label':'Independent AI label','V5 prediction'][i]+'<img loading="lazy" src="'+src+'"></div>').join('')}</section><small>${o.flags}</small></article>`).join('');window.scrollTo(0,0)}
for(let x of ['query','split','filter'])el(x).oninput=draw;el('next').onclick=()=>{let a=[...document.querySelectorAll('article')].find(x=>x.getBoundingClientRect().top>document.querySelector('nav').offsetHeight+5);if(a)scrollBy(0,a.getBoundingClientRect().top-document.querySelector('nav').offsetHeight)};draw()</script>"""
summary=f"Across 38 held-out products, the model detected {s['TP']} of 16 positive photos and raised {s['FP']} false alarms on 22 negatives. Side-aware pixel IoU was {s['both']['iou']:.1%}."
(root.parent/'Jigu-Nosepad-Review.html').write_text(page.replace('TESTSUMMARY',summary).replace('DATASET',json.dumps(items)))
