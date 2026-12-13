from prepare import *
from PIL import Image
import io
folder=root/'candidates';folder.mkdir(exist_ok=True)
records=[]
with ZipFile(sys.argv[1]) as z:
    for line in (root/'landmarks.txt').read_text().splitlines():
        idx,x1,y1,x2,y2,rad,l,r,t,b=map(int,line.split())
        d=rows[idx-1];k=d['id']
        assert k==f'real_{idx:06d}' and split_name(d)=='train_flagged' and d['view']=='0'
        im=cv2.imdecode(np.frombuffer(z.read('images/'+k+'.jpg'),np.uint8),1)
        raw=z.read('masks/'+k+'.png')
        assert hashlib.sha256(raw).hexdigest()==d['mask_sha256']
        m=cv2.imdecode(np.frombuffer(raw,np.uint8),0);before=m.copy()
        h,w=m.shape;s=w/1000
        g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        bg=int(np.median(g[:25]))
        m[(m==10)|(m==11)]=255
        for sign,hinge,pad,rim in [(1,9,11,4),(-1,8,10,3)]:
            q=m if sign>0 else m[:,::-1]
            gray=g if sign>0 else g[:,::-1]
            q[(q==hinge)]=rim
            xa,xb,ya,yb=[round(u*s) for u in [35+l*2,35+r*2,110+t*2,110+b*2]]
            patch=q[ya:yb,xa:xb];tone=gray[ya:yb,xa:xb]
            patch[(tone<bg-12)&~np.isin(patch,[1,2])]=hinge
            xa,xb,ya,yb=[round(u*s) for u in [380,500,155,325]]
            patch=q[ya:yb,xa:xb];tone=gray[ya:yb,xa:xb]
            y,x=np.indices(patch.shape,dtype=np.float32)/(2*s)
            f=np.clip(((x-x1)*(x2-x1)+(y-y1)*(y2-y1))/((x2-x1)**2+(y2-y1)**2),0,1)
            distance=((x-x1-f*(x2-x1))**2+(y-y1-f*(y2-y1))**2)**.5
            candidate=(distance<=rad)&(tone<bg-4)&(tone>76)&~np.isin(patch,[1,2,5])
            patch[candidate]=pad
        assert not np.isin(m, list(range(12,255))).any()
        path=folder/(k+'.png');cv2.imwrite(str(path),m,[16,3])
        records.append([k,d['flags'],'REVIEW_REQUIRED',int((m!=before).sum()),*[int((m==i).sum()) for i in range(8,12)],int((m==255).sum()),hashlib.sha256(path.read_bytes()).hexdigest()])
    from extra import apply,marks
    for i in marks: records.append(apply(z,rows[i-1],folder))
with (root/'candidate_log.csv').open('w',newline='') as f:
    writer=csv.writer(f);writer.writerow(['id','flags','status','changed','left_hinge','right_hinge','left_pad','right_pad','unknown','sha256']);writer.writerows(records)
print(len(records),[r[0] for r in records if min(r[4:8])==0])
