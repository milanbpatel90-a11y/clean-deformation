from playwright.sync_api import sync_playwright
from pathlib import Path
import json,sys
from PIL import Image,ImageDraw
root=Path(sys.argv[1]);viewer=root/'Jigu_V77_Offline_Viewer.html'
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--use-angle=swiftshader','--enable-unsafe-swiftshader']);pg=b.new_page(viewport={'width':1100,'height':850},device_scale_factor=1);errs=[];pg.on('pageerror',lambda e:errs.append(str(e)));pg.set_content(viewer.read_text());pg.wait_for_function('window.ready===true || window.error',timeout=20000);print(pg.locator('#status').inner_text());assert pg.evaluate('window.ready===true');results={}
 for view in ['front','side','angle']:
  pg.click('#'+view);pg.wait_for_timeout(250);pg.locator('#stage').screenshot(path=str(root/(view+'.png')));results[view]=pg.evaluate('window.drawError')
 a=pg.evaluate('pupilAlign([100,100],[226,100],63)');assert a['pxPerMm']==2 and a['center']==[163,100];assert all(x==0 for x in results.values()) and not errs
 (root/'browser_tests.json').write_text(json.dumps({'browser':b.version,'headless':True,'renderer':pg.evaluate('window.renderer'),'draw_errors':results,'page_errors':errs,'pupil_scale_synthetic_test':a,'real_face_fit_tested':False,'camera_tracking_tested':False,'file_navigation':'blocked by environment; HTML loaded via set_content'},indent=2));b.close()
images=[Image.open(root/(v+'.png')).convert('RGB') for v in ['front','side','angle']];w=720;h=round(images[0].height*w/images[0].width);out=Image.new('RGB',(w,3*(h+40)+35),'#f7f4ef');d=ImageDraw.Draw(out);d.text((12,10),'Jigu V7.7 | Actual offline browser render (diagnostic)',fill='#30251f')
for i,(v,img) in enumerate(zip(['Front','Side','Oblique'],images)):
 y=35+i*(h+40);d.text((12,y+9),v,fill='#30251f');out.paste(img.resize((w,h)),(0,y+35))
out.save(root/'browser_preview.jpg',quality=90)
