from PIL import Image,ImageDraw
import csv,hashlib
from pathlib import Path
D=list(csv.DictReader(open('v5/index.csv')))
ids=[int(r['id'][-6:]) for r in csv.DictReader(open('v5/manifest.csv')) if int(r['label_left'])]+[93,937]
ids.sort()
if __name__=='__main__':
 for v in [1,2,3]:
  for ii,group in enumerate([ids,[i for i in range(1,1001,4) if i not in ids]]):
   sheet=Image.new('RGB',(1000,80*((len(group)+9)//10)))
   for j,i in enumerate(group):
    p=Path('images/real_%06d.jpg'%(i+v))
    assert hashlib.sha256(p.read_bytes()).hexdigest()==D[i+v-1]['source_sha256']
    im=Image.open(p);im.draft('RGB',(400,200));x=[0,60,12,150][v]
    t=im.resize((400,200)).crop((x,60,x+100,140));d=ImageDraw.Draw(t);d.text((0,0),str(i),fill='red')
    for a in range(20,100,20):
     for b in range(20,80,20):d.point((a,b),fill='red')
    sheet.paste(t,((j%10)*100,(j//10)*80))
   sheet.save('s%d%d.jpg'%(v,ii),quality=95)
