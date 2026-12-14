from predict import *
from collections import Counter
gate=joblib.load(root/'gate.joblib')
out=root/'transfer_combined';out.mkdir(exist_ok=True)
scores=[]
for f in sorted((root/'transfer').glob('*.png')):
 k=f.stem;i=int(k[-6:])
 xs=[c.imread(str(root.parent/'v6/crops'/('real_%06d.png'%j))) for j in (i-2,i-1,i)]
 g=float(gate.predict_proba([product(xs)])[0,1]);p=read(k,'transfer_outputs')
 if g<.35:p[:]=0
 c.imwrite(str(out/f.name),p)
 a=read(k,'transfer_labels')==1;b=p>0
 scores.append([k,g,int((a&b).sum()),int((a|b).sum()),int(a.any()),int(b.any())])
with open(root/'transfer_gated.csv','w') as o:
 w=csv.writer(o);w.writerow('id gate intersection union actual predicted'.split());w.writerows(scores)
print(sum(x[2] for x in scores)/sum(x[3] for x in scores),Counter(tuple(x[-2:]) for x in scores))
