"""Exercise failure behavior in real Chromium when CDN modules unavailable; no webcam."""
from pathlib import Path
from threading import Thread
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from playwright.sync_api import sync_playwright
import json
root=Path(__file__).resolve().parents[1]
class Quiet(SimpleHTTPRequestHandler):
 def log_message(self,*args): pass
server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(root)))
Thread(target=server.serve_forever,daemon=True).start()
try:
 with sync_playwright() as p:
  browser=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
  page=browser.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  page.route('https://**/*',lambda route:route.abort())
  page.goto(f'http://127.0.0.1:{server.server_port}/');page.wait_for_function("document.querySelector('#status').textContent.startsWith('Initialization failed:')",timeout=15000)
  assert page.locator('#start').is_disabled();assert page.locator('#stop').is_enabled();assert not errors
  page.locator('#mirror').uncheck();assert not page.locator('#stage').evaluate("e=>e.classList.contains('mirror')")
  page.locator('#pd').fill('63');assert 'User-entered PD' in page.locator('#calibration').inner_text()
  page.locator('#stop').click();assert page.locator('#status').inner_text()=='Camera stopped.'
  report={'browser':browser.version,'cdn_blocked_intentionally':True,'failure_message_visible':True,'start_disabled_when_unavailable':True,'mirror_toggle':True,'pd_input_label':True,'stop_control':True,'uncaught_errors':errors,'webgl_render_tested':False,'actual_mediapipe_tested':False,'webcam_tested':False,'depth_occlusion_render_tested':False}
  (root/'browser_smoke.json').write_text(json.dumps(report,indent=2)+'\n');print(report);browser.close()
finally: server.shutdown()
