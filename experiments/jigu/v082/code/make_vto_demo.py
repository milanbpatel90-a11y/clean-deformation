"""Copy the existing V7.9.2.1 tracker unchanged; replace only model assets and startup port."""
import argparse,zipfile,json,hashlib,shutil
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('tracking_zip');p.add_argument('model');p.add_argument('fit');p.add_argument('output');a=p.parse_args();dest=Path(a.output)
 if dest.exists():raise SystemExit('output folder must not exist')
 model=Path(a.model);meta=json.loads(Path(a.fit).read_text());assert meta['asset_status']=='diagnostic_only' and not meta['production_ready'];assert sha(model)==meta['glb_sha256'];dest.mkdir()
 with zipfile.ZipFile(a.tracking_zip) as z:
  for n in z.namelist():
   assert not Path(n).is_absolute() and '..' not in Path(n).parts
  z.extractall(dest)
 originals={str(p.relative_to(dest)):sha(p) for p in dest.rglob('*') if p.is_file()}
 shutil.copyfile(model,dest/'assets/jigu_v79.glb');meta['model_url']='assets/jigu_v79.glb';(dest/'assets/fit.json').write_text(json.dumps(meta,indent=2)+'\n');start=dest/'START_JIGU.bat';start.write_text('@echo off\ncd /d "%~dp0"\necho Open http://localhost:8002/ in Chrome. Select 480p.\npy -3.12 -m http.server 8002 --bind 127.0.0.1\npause\n')
 changed=[k for k,v in originals.items() if sha(dest/k)!=v];assert set(changed)=={'assets/jigu_v79.glb','assets/fit.json','START_JIGU.bat'};report={'tracking_archive_sha256':sha(a.tracking_zip),'changed_files':changed,'all_other_files_byte_identical':True,'model_sha256':sha(dest/'assets/jigu_v79.glb'),'original_tracker_source_hashes':{k:v for k,v in originals.items() if k.endswith(('.mjs','.js','.html','.css'))},'actual_browser_tested':False,'model_scale_assumed':True};(dest/'V8_demo_integrity.json').write_text(json.dumps(report,indent=2)+'\n');(dest/'V8_DEMO_README.txt').write_text('Experimental V8 model only. V7.9.2.1 tracker code is unchanged. Start on localhost:8002, select 480p inference and candidate mode. The original interface may say V7.8 model verified because its code is unchanged. New product geometry and physical fit have not been verified with live webcam. Default PD is illustrative. No merchant release. Stop the previous server before running.\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
