"""Limited intra-component triangle intersection screen, not full mesh certification."""
import numpy as np

def triangle_overlap(a,b,eps=1e-8):
    # SAT: face normals and edge cross-products; also in-plane edge normals
    # for coplanar triangles. Touching counts as overlap.
    e=np.roll(a,-1,axis=0)-a;f=np.roll(b,-1,axis=0)-b
    na=np.cross(e[0],e[1]);nb=np.cross(f[0],f[1]);axes=np.vstack([na,nb,np.cross(e[:,None,:],f[None,:,:]).reshape(-1,3),np.cross(na,e),np.cross(nb,f)])
    norm=np.linalg.norm(axes,axis=1);axes=axes[norm>eps];axes=axes/np.linalg.norm(axes,axis=1)[:,None]
    pa=a@axes.T;pb=b@axes.T
    return not bool(np.any((pa.max(0)<pb.min(0)-eps)|(pb.max(0)<pa.min(0)-eps)))

def screen(v,f):
    v=np.asarray(v,float);f=np.asarray(f,int);t=v[f];lo=t.min(1);hi=t.max(1);shared=np.round(t,7);count=0;examples=[];pairs=0
    for i in range(len(f)):
        ids=np.flatnonzero(np.all((hi[i]>=lo[i+1:]-1e-8)&(hi[i+1:]>=lo[i]-1e-8),axis=1))+i+1
        if not len(ids):continue
        # Adjacent or coordinate-sharing faces intentionally excluded. May miss crossings of such faces.
        same=np.any(np.all(shared[i,None,:,None,:]==shared[ids,:, :][:,None,:,:],axis=-1),axis=(1,2));ids=ids[~same]
        for j in ids:
            pairs+=1
            if triangle_overlap(t[i],t[j]):
                count+=1
                if len(examples)<20:examples.append([i,int(j)])
    return {'nonadjacent_intersect_or_touch_pairs':count,'aabb_candidates_tested':pairs,'examples':examples}

def asset_screen(a,q):
    return {n:screen(q[n],f) for n,(_,f,_) in a.mesh.items() if n!='Frame'}
