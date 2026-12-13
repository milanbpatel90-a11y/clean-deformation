import torch,numpy as np,csv,json,sys
from pathlib import Path
torch.set_num_threads(3)
def predict(net,x,flip):
    t=torch.from_numpy(x).permute(0,3,1,2)
    with torch.inference_mode():
        raw=net(t)
        if flip:
            rev=net(t.flip(-1)).flip(-1)[:,[0,2,1,4,3,5,7,6,9,8]]
            return (raw+rev)*.5
        return raw
def prepare():
    root=Path('v4')
    net=torch.jit.load(str(root/'Jigu-CPU.torchscript')).eval()
    X=np.load(root/'cache.npz')['x'];Y=np.load(root/'cache.npz')['y']
    old=np.load(root/'predictions_320x160.npz')
    rows=list(csv.DictReader(open(root/'index.csv')))
    assert len(set(r['product'] for r in rows))==len(set((r['product'],r['split']) for r in rows))
    for split in ['val','test']:
        idx=[i for i,r in enumerate(rows) if r['split']==split]
        parts=[[],[]]
        for j in range(0,len(idx),8):
            ids=idx[j:j+8]
            for f in (0,1):
                z=predict(net,X[ids],f)
                if not f:
                    for k,mask in zip(ids,z.argmax(1).numpy()):assert np.array_equal(mask,old[rows[k]['id']])
                m,l=z[:,:8].max(1);h,s=z[:,8:].max(1)
                parts[f].append(np.stack((l.numpy(),s.numpy()+8,(h-m).numpy()),axis=1).astype('float32'))
        np.savez('/tmp/'+split,raw=np.concatenate(parts[0]),flip=np.concatenate(parts[1]),y=Y[idx],ids=idx)
        print(split,'ok',flush=True)
if __name__=='__main__':prepare()
