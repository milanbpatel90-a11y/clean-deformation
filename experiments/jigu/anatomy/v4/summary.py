from prepare import *
import base64
path=root/'Jigu-Benchmark.html'
s=path.read_text()
def pct(t):return f'{float(t)*100:.1f}%'
section='''<h2>V3 and V4 at original image dimensions</h2><p>Both outputs were resized with nearest-neighbour interpolation to the same V2 mask dimensions. The primary test covers 38 products. The sunglasses subset covers only seven products. These results are exploratory because V3 errors guided V4 development.</p><table><tr><th>Group</th><th>Photos</th><th>V3</th><th>V4</th><th>Change in points</th></tr>'''
for d in csv.DictReader(open(root/'native.csv')):
    label={'primary':'Primary test','all':'All test','view_0':'Front','view_1':'Angled','view_2':'Side','view_3':'Folded','flagged':'Flagged test'}.get(d['group'],d['group'].capitalize())
    section+=f"<tr><td>{label}</td><td>{d['images']}</td><td>{pct(d['v3_miou'])}</td><td>{pct(d['v4_miou'])}</td><td>{100*float(d['change']):+.1f}</td></tr>"
section+='</table><h2>V4 at 320 × 160</h2>'
s=s.replace('<section>',section+'<section>',1)
(root/'Jigu-V4-Benchmark.html').write_text(s)
