from mesh76 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

def preview(a,parts,path):
 old={n:mesh(v,f) for n,(v,f,_) in a.mesh.items() if n!='Frame'}
 fig,ax=plt.subplots(2,3,figsize=(13,7),layout='constrained');fig.patch.set_facecolor('#f7f8fa')
 colors={'Lens':np.array([.76,.87,.91]),'Rim':np.array([.35,.21,.13]),'Temple':np.array([.35,.21,.13]),'Hinge':np.array([.63,.56,.47]),'Bridge':np.array([.35,.21,.13])}
 views=[('Front',np.array([[1,0,0],[0,1,0],[0,0,1.]])),('Side',np.array([[0,0,-1],[0,1,0],[1,0,0.]])),('Oblique',np.array([[.866,0,.5],[-.17,.94,.294],[-.47,-.342,.814]]))]
 for row,items in enumerate([old,parts]):
  for col,(label,R) in enumerate(views):
   x=ax[row,col];polys=[];rgb=[];depth=[]
   for n,m in items.items():
    t=m.triangles@R.T;norm=m.face_normals@R.T;light=np.clip(.65+.35*norm[:,2]+.15*norm[:,1],.45,1.1);c=next(c for k,c in colors.items() if n.endswith(k));color=np.clip(c[None,:]*light[:,None],0,1);polys.extend(t[:,:,:2]);rgb.extend(color);depth.extend(t[:,:,2].mean(1))
   order=np.argsort(depth);x.add_collection(PolyCollection(np.array(polys)[order],facecolors=np.array(rgb)[order],edgecolors='none',antialiased=False));x.autoscale_view();x.set_aspect('equal');x.axis('off');x.set_title(('Source' if row==0 else 'V7.6 diagnostic')+' · '+label,fontsize=11,fontweight='medium',color='#263248')
 fig.suptitle('Jigu V7.6  |  Round-acetate catalog dimensional test',fontsize=17,fontweight='bold',color='#263248');fig.text(.5,.004,'Actual mesh projections • lens color is a visualization aid • not a photo reconstruction of Zenni P101235',ha='center',fontsize=9,color='#526075');fig.savefig(path,dpi=140,bbox_inches='tight',facecolor=fig.get_facecolor());plt.close(fig)
if __name__=='__main__':
 import sys
 a=Asset(Path(sys.argv[1])/'templates/round_acetate.glb');preview(a,build(a)[0],sys.argv[2])
