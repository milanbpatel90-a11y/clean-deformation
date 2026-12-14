import base64,sys
from pathlib import Path
p=Path(sys.argv[1]);dest=Path(sys.argv[2]);dest.write_text(Path(__file__).with_name('viewer_template.html').read_text().replace('__MODEL__',base64.b64encode(p.read_bytes()).decode()))
