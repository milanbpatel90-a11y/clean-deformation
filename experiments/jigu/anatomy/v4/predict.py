from prepare import root
from network import Jigu,torch
import cv2,numpy as np,sys
def load():
    ck=torch.load(root/'jigu.pt',map_location='cpu',weights_only=True)
    net=Jigu()
    net.load_state_dict(ck['state'])
    return net.to(memory_format=torch.channels_last).eval()
def predict(net,image):
    rgb=cv2.resize(image,(320,160),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
    with torch.inference_mode():
        logits=net(torch.from_numpy(rgb).permute(2,0,1).unsqueeze(0))
    mask=logits.argmax(1)[0].numpy().astype('uint8')
    return cv2.resize(mask,image.shape[1::-1],interpolation=cv2.INTER_NEAREST_EXACT)
if __name__=='__main__':
    torch.set_num_threads(4)
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument('photo');p.add_argument('output')
    a=p.parse_args()
    if Path(a.output).exists() or Path(a.output).suffix.lower()!='.png':p.error('Choose a new PNG file')
    image=cv2.imread(a.photo)
    if image is None: p.error('Cannot read photograph')
    assert cv2.imwrite(a.output,predict(load(),image))
