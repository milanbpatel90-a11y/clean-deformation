from playwright.sync_api import sync_playwright
from pathlib import Path
import json,sys
from PIL import Image,ImageDraw
root=Path(sys.argv[1]);viewer=root/'Jigu_V78_Auto_Try_On.html'
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--use-angle=swiftshader','--enable-unsafe-swiftshader']);pg=b.new_page(viewport={'width':1100,'height':850},device_scale_factor=1);errs=[];pg.on('pageerror',lambda e:errs.append(str(e)));pg.set_content(viewer.read_text());pg.wait_for_function('window.ready===true || window.error',timeout=20000);assert pg.evaluate('window.ready===true');results={}
 for view in ['front','side','angle']:
  pg.click('#'+view);pg.wait_for_timeout(150);pg.locator('#stage').screenshot(path=str(root/(view+'.png')));results[view]=pg.evaluate('window.drawError')
 synthetic=pg.evaluate('''()=>{const lm=Array.from({length:478},()=>({x:.5,y:.5}));lm[468]={x:.4,y:.4};lm[473]={x:.6,y:.4};lm[1]={x:.5,y:.55};return alignFromLandmarks(lm,800,600,800,600,64)}''');assert abs(synthetic['pxPerMm']-2.5)<1e-8
 rejected=pg.evaluate('''()=>{const lm=Array.from({length:478},()=>({x:.5,y:.5}));lm[468]={x:.4,y:.4};lm[473]={x:.6,y:.4};lm[1]={x:.6,y:.55};try{alignFromLandmarks(lm,800,600,800,600,64);return false}catch(e){return true}}''');assert rejected
 pg.evaluate('''()=>{const lm=Array.from({length:478},()=>({x:.5,y:.5}));lm[468]={x:.4,y:.4};lm[473]={x:.6,y:.4};lm[1]={x:.5,y:.55};applyFace(lm,800,600,false)}''');assert pg.locator('#autoStatus').inner_text().startswith('Automatic frontal alignment');assert pg.evaluate('window.drawError')==0
 pg.click('#stopCam');assert pg.locator('#autoStatus').inner_text()=='Camera stopped.';assert not errs and all(x==0 for x in results.values());(root/'browser_tests.json').write_text(json.dumps({'browser':b.version,'renderer':pg.evaluate('window.renderer'),'draw_errors':results,'page_errors':errs,'synthetic_landmark_alignment':synthetic,'off_center_nose_rejected':rejected,'synthetic_alignment_render':True,'stop_control_tested':True,'actual_mediapipe_inference_tested':False,'actual_webcam_tested':False,'actual_face_fit_tested':False},indent=2));b.close()
imgs=[Image.open(root/(v+'.png')).convert('RGB') for v in ['front','side','angle']];w=780;h=round(imgs[0].height*w/imgs[0].width);out=Image.new('RGB',(w,3*(h+32)+30),'#f7f4ef');d=ImageDraw.Draw(out);d.text((12,9),'Jigu V7.8 | Actual browser render (diagnostic)',fill='#30251f')
for i,(v,img) in enumerate(zip(['Front','Side','Oblique'],imgs)):
 y=30+i*(h+32);d.text((12,y+8),v,fill='#30251f');out.paste(img.resize((w,h)),(0,y+30))
out.save(root/'browser_preview.jpg',quality=90)
