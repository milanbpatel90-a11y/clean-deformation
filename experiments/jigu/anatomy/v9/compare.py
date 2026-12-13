from prep import *
import json
def calc(m,y):
 p=(m>0)&(y!=255);a=y==1
 I=int((a&p).sum());U=int((a|p).sum())
 status='Correct absence' if U==0 else 'False positive' if not a.any() else 'Missed pad' if not p.any() else 'Mask predicted'
 return [status,'N/A' if U==0 else round(100*I/U,3),I,U]
def read(folder,k):return c.imread(str(root/folder/(k+'.png')),0)
def masks(k,group):
 name='combined' if group in ('val','test') else 'outputs'
 if k.startswith('ext'):y=c.imread(str(root/'external'/(k[3:]+'_mask.png')),0)
 else:y=read('labels',k)
 return y,read('old/'+name,k),read(name,k)
def compare():
 out=[]
 for row in sorted(rows,key=lambda x:(x['id']!='real_000604',x['id'])):
  k=row['id'];s=row['split'];a,b,d=masks(k,s)
  out.append([k,'sunglasses',('folded CV' if s=='train' else 'folded '+s),*calc(b,a),*calc(d,a)])
 for k in ['ext9','ext16','ext20','ext22','ext23']:
  a,b,d=masks(k,'external');out.append([k,'sunglasses','open',*calc(b,a),*calc(d,a)])
 for f in sorted((root/'transfer').glob('*.png')):
  k=f.stem;y=read('transfer_labels',k);d=read('transfer_outputs',k)
  out.append([k,'eyeglasses','folded transfer','No comparison','N/A','N/A','N/A',*calc(d,y)])
 assert len(out)==118
 with open(root/'comparison.csv','w') as f:
  w=csv.writer(f);w.writerow('id category group V8_CUDA_status V8_IoU_pct V8_intersection V8_union V9_CPU_status V9_IoU_pct V9_intersection V9_union'.split());w.writerows(out)
 for g in sorted(set(x[2] for x in out)):
  from collections import Counter
  a=[x for x in out if x[2]==g];u=sum(x[-1] for x in a)
  print(g,len(a),Counter(x[-4] for x in a),sum(x[-2] for x in a)/u if u else 'NA')
def preview():
 sheet=np.full((3*194+45,920,3),248,np.uint8)
 for j,t in enumerate(['Source','AI reference','V8 CUDA','V9 CPU']):c.putText(sheet,t,(230*j+8,30),0,.6,(70,59,16),1,c.LINE_AA)
 for i,k in enumerate(['real_000604','real_000976','real_000996']):
  a,b,d=masks(k,'train' if i==0 else 'test')
  im=c.imread(str(root/'rgb'/(k+'.png')))
  for j,m in enumerate([a*0,a,b,d]):
   z=im.copy();p=m==1;z[p]=z[p]*.28+[151,143,0]
   y=45+i*194;x=j*230
   sheet[y:y+174,x+4:x+222]=c.resize(z,(218,174),interpolation=c.INTER_AREA)
  msg='No visible pads in all three masks' if i==0 else f"{calc(b,a)[1]:.2f}% to {calc(d,a)[1]:.2f}%"
  c.putText(sheet,k+'    '+msg,(10,y+190),0,.49,(67,54,30),1,c.LINE_AA)
 c.imwrite(str(root.parent/'Jigu-V9-Examples.png'),sheet)
if __name__=='__main__':preview();compare()
