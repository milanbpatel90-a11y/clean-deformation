from prepare import *
import base64,json
from network import names
m=json.loads((root/'metrics.json').read_text())
colors=np.array([list(bytes.fromhex(x))[::-1] for x in 'ffffff 346cb0 188894 d12654 e07d10 9c42ba 14804d 78b935 c59818 995c32 ea6cad 8063cb'.split()]+[[0,0,0]]*243+[[87,226,255]],np.uint8)
data=np.load(root/'cache.npz')
pred=np.load(root/'predictions_320x160.npz')
def b64(x):
    return 'data:image/png;base64,'+base64.b64encode(cv2.imencode('.png',x)[1]).decode()
samples={r['id']:r for r in csv.DictReader(open(root/'per_image.csv'))}
pics=[]
for i,r in enumerate(rows):
    if r['split']!='test':continue
    k=r['id'];v=['Front','Angled','Side','Folded'][int(r['view'])]
    pics.append([k,v,r['category'],r['flags'],round(float(samples[k]['present_union_miou'])*100,1),b64(np.hstack([data['x'][i][:,:,::-1],colors[data['y'][i]],colors[pred[k]]]))])
pct=lambda x:f'{float(x)*100:.1f}%'
s="""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Jigu V4 | V2 benchmark</title><style>body{max-width:1000px;margin:30px auto;padding:0 20px;color:#16354a;background:#f3f6f9;font:16px/1.5 system-ui}h1{font-size:32px;line-height:1.15}h2{margin-top:30px;font-size:22px}b{color:#006b63}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;background:white}td,th{text-align:right;padding:7px;border-bottom:1px solid #dce5ea}td:first-child,th:first-child{text-align:left}small{color:#885119}select,button{padding:8px;border-radius:5px;border:1px solid #a7b9c3;background:white;font:inherit;margin:3px}img{width:100%}header{display:grid;grid-template-columns:repeat(3,1fr);text-align:center;font-weight:bold}section{background:#143749;color:white;padding:20px;border-radius:10px}span{display:inline-block;margin-right:10px;font-size:14px}i{display:inline-block;width:12px;height:12px;margin-right:3px}</style>"""
a=m['test']
s+=f"""<small>JIGU / EXPERIMENTAL CPU MODEL</small><h1>How closely does the model match V2?</h1><section><strong style="font-size:30px">{pct(a['miou'])} mean IoU</strong> &nbsp; · &nbsp; {pct(a['dice'])} mean Dice &nbsp; · &nbsp; {a['n']} test photos from {a['products']} products<br>Product bootstrap interval for mean IoU &nbsp; {pct(a['bootstrap95'][0])} – {pct(a['bootstrap95'][1])}</section>
<p>The reference masks were generated with automation. Shared annotation errors can raise agreement. These results cannot establish independent accuracy. The network learned nine anatomical classes plus background. Nose pads have no unflagged examples. Class IDs 10, 11 and 255 are excluded from scoring.</p>
<h2>Product split and camera angle</h2>
<table><tr><th>Group</th><th>Photos</th><th>Mean IoU</th><th>Mean Dice</th><th>Prior IoU</th></tr>"""
for k,title in [('val','Validation'),('test','Primary test'),('view_0','Front'),('view_1','Angled'),('view_2','Side'),('view_3','Folded'),('eyeglasses','Eyeglasses'),('sunglasses','Sunglasses'),('test_flagged','Flagged test'),('test_all','All test')]:
    a=m[k];s+=f"<tr><td>{title}</td><td>{a['n']}</td><td>{pct(a['miou'])}</td><td>{pct(a['dice'])}</td><td>{pct(a['prior_miou'])}</td></tr>"
s+='</table><p>The prior predicts the most frequent training label at each position for the supplied camera angle. The network sees only RGB pixels. Group scores use pooled counts, averaged across foreground classes with a nonempty union.</p><h2>Unflagged test set by class</h2><table><tr><th>Component</th><th>IoU</th><th>Dice</th><th>Precision</th><th>Recall</th></tr>'
for r in csv.DictReader(open(root/'classes.csv')):
    if r['group']=='test':s+='<tr><td>'+r['class'].replace('_',' ').capitalize()+'</td>'+''.join('<td>'+pct(r[k])+'</td>' for k in ['iou','dice','precision','recall'])+'</tr>'
s+='''</table><h2>Inspect all 152 held-out images</h2><p>Images are shown at the model's working resolution of 320 × 160. Individual IoU averages only classes present in the prediction or reference.</p><select id="f"><option>Lowest IoU first</option><option>ID order</option><option>Flagged only</option><option>Front</option><option>Angled</option><option>Side</option><option>Folded</option></select><button id="p">Previous</button><button id="n">Next</button><p id="info"></p><header><div>Model input</div><div>V2 reference</div><div>Prediction</div></header><img id="sample" alt="Original photograph, reference mask and model prediction">'''
for j in range(1,12):s+='<span><i style="background:#'+colors[j,::-1].tobytes().hex()+'"></i>'+names[j].replace('_',' ')+'</span>'
s+='<script>const all='+json.dumps(pics)+''';let subset,pos;const get=id=>document.getElementById(id);function show(){let [id,view,kind,flag,score,src]=subset[pos];get('info').textContent=(pos+1)+' / '+subset.length+' · '+id+' · '+kind+' · '+view+' · '+score+'% IoU '+flag;get('sample').src=src}function filter(){let f=get('f');subset=all.filter(r=>f.selectedIndex<2||(f.selectedIndex===2?!!r[3]:r[1]===f.value));if(f.selectedIndex!==1)subset.sort((a,b)=>a[4]-b[4]);pos=0;show()}get('f').onchange=filter;get('p').onclick=()=>{pos=(pos+subset.length-1)%subset.length;show()};get('n').onclick=()=>{pos=(pos+1)%subset.length;show()};filter()</script>'''
(root/'Jigu-Benchmark.html').write_text(s)
