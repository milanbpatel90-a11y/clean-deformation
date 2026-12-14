from prepare import root
from predict import load,torch
import numpy as np
torch.set_num_threads(4)
net=load()
x=torch.from_numpy(np.load(root/'cache.npz')['x']).permute(0,3,1,2)
with torch.inference_mode():
    module=torch.jit.trace(net,x[:1])
    module.save(str(root/'Jigu-CPU.torchscript'))
    restored=torch.jit.load(str(root/'Jigu-CPU.torchscript')).eval()
    for a in [x[192:193],x[600:604],x[994:1000]]:
        torch.testing.assert_close(restored(a),net(a))
print('Export verified')
