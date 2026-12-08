"""Retrieve only the exact SKU URLs documented on the official page. No substitution."""
import json,sys,hashlib,io
from pathlib import Path
import requests
from PIL import Image

def fetch(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True);ref=json.loads((root/'reference.json').read_text());report={}
    for view,url in ref['image_urls'].items():
        try:
            r=requests.get(url,timeout=30);r.raise_for_status();im=Image.open(io.BytesIO(r.content));im.load();assert im.width>=300 and im.height>=100,'image too small';path=out/(view+'.jpg');path.write_bytes(r.content);report[view]={'status':'retrieved_unreviewed','source':url,'size':[im.width,im.height],'sha256':hashlib.sha256(r.content).hexdigest(),'path':path.name}
        except Exception as e:report[view]={'status':'unavailable','source':url,'error':str(e)}
    (out/'reference_acquisition.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));return report
if __name__=='__main__':fetch(*sys.argv[1:3])
