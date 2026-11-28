// Install three@0.162.0, playwright-core and gltf-validator under output/gltf-validation.
// Set CHROME_PATH on platforms without the standard Windows Chrome installation.
const fs = require('node:fs');
const path = require('node:path');
const deps = path.resolve('output/gltf-validation/node_modules');
const { chromium } = require(path.join(deps, 'playwright-core'));
const validator = require(path.join(deps, 'gltf-validator'));
const phase2 = process.argv.includes('--phase2');
const phase3 = process.argv.includes('--phase3');
const root = path.resolve(phase3 ? 'reports/production_hardening_phase3' : phase2 ? 'reports/production_hardening_phase2' : 'reports/production_hardening');
const previews = path.join(root, 'previews');
const three = path.join(deps, 'three');
const html = `<style>*{margin:0}canvas{display:block}</style><script type="importmap">
{"imports":{"three":"/three/build/three.module.js","three/addons/":"/three/examples/jsm/"}}
</script><script type="module">
import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
renderer.setSize(400,300); document.body.append(renderer.domElement);
const scene=new THREE.Scene();scene.background=new THREE.Color(0xe6e8ed);
scene.add(new THREE.HemisphereLight(0xffffff,0x888888,2.6));
const light=new THREE.DirectionalLight(0xffffff,2);light.position.set(2,4,3);scene.add(light);
let model;
window.load=async name=>{
 if(model){scene.remove(model);model.traverse(o=>{o.geometry?.dispose();for(const m of [].concat(o.material||[]))m.dispose()})}
 model=(await new GLTFLoader().loadAsync('/asset/'+name)).scene;scene.add(model);
};
window.renderView=(view)=>{
 const directions={front:[0,0,1],side:[1,0,0],top:[0,1,0],quarter:[.85,.45,1],hinge:[.8,.3,1]};
 const part=view==='hinge'?(model.getObjectByName('LeftHinge')||model.getObjectByName('LeftTemple')):null;
 const box=new THREE.Box3().setFromObject(part||model), size=box.getSize(new THREE.Vector3());
 const center=box.getCenter(new THREE.Vector3()), radius=Math.max(size.x,size.y,size.z)*(part?2:.58);
 const camera=new THREE.OrthographicCamera(-radius*4/3,radius*4/3,radius,-radius,.00001,radius*30);
 camera.position.copy(center).addScaledVector(new THREE.Vector3(...directions[view]).normalize(),radius*6);
 if(view==='top')camera.up.set(0,0,-1);
 camera.lookAt(center);renderer.render(scene,camera);
};
</script>`;

(async () => {
  fs.mkdirSync(previews, {recursive:true});
  const files = new Map();
  if (phase3) {
    for (const name of fs.readdirSync(path.join(root,'samples')).filter(n=>n.endsWith('.glb'))) files.set(name,path.join(root,'samples',name));
  } else if (phase2) {
    for (const name of fs.readdirSync(root).filter(n=>n.endsWith('.glb'))) files.set(name,path.join(root,name));
  } else {
    for (const name of fs.readdirSync(path.join(root, 'candidates')).filter(n=>n.endsWith('.glb'))) {
      files.set('after_'+name, path.join(root,'candidates',name));
      if(fs.existsSync(path.join('templates',name))) files.set('before_'+name,path.resolve('templates',name));
    }
    for(const name of fs.readdirSync('templates').filter(n=>n.endsWith('.glb'))) {
      files.set('before_'+name,path.resolve('templates',name));
    }
  }
  const results = {};
  for(const [name,file] of files) {
    const report=await validator.validateBytes(new Uint8Array(fs.readFileSync(file)),{maxIssues:20});
    results[name]={validator:report.validatorVersion,issues:report.issues};
  }
  fs.writeFileSync(path.join(root,'glb_validation_report.json'),JSON.stringify(results,null,2));
  const browser=await chromium.launch({executablePath:process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader'],headless:true});
  try {
    const page=await browser.newPage({viewport:{width:400,height:300}});
    await page.route('http://preview.local/**', async route=>{
      const url=new URL(route.request().url());
      if(url.pathname==='/') return route.fulfill({body:html,contentType:'text/html'});
      if(url.pathname.startsWith('/asset/')) return route.fulfill({path:files.get(url.pathname.slice(7))});
      const module=path.resolve(three,'.'+url.pathname.slice(6));
      if(!module.startsWith(three+path.sep)||!fs.existsSync(module)) return route.abort();
      return route.fulfill({path:module,contentType:'text/javascript'});
    });
    await page.goto('http://preview.local/');
    await page.waitForFunction(()=>typeof window.load==='function');
    for(const [name] of (process.argv.includes("--viewer-only") ? [] : files)) {
      await page.evaluate(name=>window.load(name),name);
      for(const view of ['front','side','top','quarter','hinge']) {
        await page.evaluate(view=>window.renderView(view),view);
        await page.screenshot({path:path.join(previews,name.replace('.glb','')+'_'+view+'.png')});
      }
    }
    const viewerChecks = [];
    for(const viewport of [{width:1280,height:800},{width:390,height:844}]) {
      const viewer = await browser.newPage({viewport});
      viewer.on("pageerror", error => console.error(error.message));
      viewer.on("console", msg => { if(msg.type()==="error") console.error(msg.text()); });
      await viewer.route('**/*', async route => {
        const url = new URL(route.request().url());
        const prefix = '/npm/three@0.162.0/';
        if(url.pathname.startsWith(prefix)) return route.fulfill({path:path.join(three,url.pathname.slice(prefix.length)),contentType:'text/javascript',headers:{'Access-Control-Allow-Origin':'*'}});
        if(url.hostname !== 'viewer.local') return route.fulfill({body:'',contentType:'text/javascript',headers:{'Access-Control-Allow-Origin':'*'}});
        if(url.pathname === '/') return route.fulfill({path:path.resolve('viewer/index.html'),contentType:'text/html'});
        if(url.pathname === '/api/auth/me') return route.fulfill({json:{user:{role:'viewer',username:'local-test',display_name:'Local reviewer'},permissions:[]}});
        if(url.pathname === '/model.glb') return route.fulfill({path:files.get(phase3 ? 'browline_2.glb' : phase2 ? 'browline_combined_review.glb' : 'after_browline_orange.glb')});
        return route.fulfill({status:404,body:''});
      });
      await viewer.goto('http://viewer.local/?glb=/model.glb');
      await viewer.getByText('Loaded · Drag to rotate · Scroll to zoom',{exact:true}).waitFor();
      if (phase2 || phase3) {
        await viewer.locator('#tryon-btn').click();
        await viewer.getByText('Try-on requires an approved model with calibrated landmarks',{exact:true}).waitFor();
      }
      const screenshot = path.join(previews,'viewer_'+viewport.width+'.png');
      await viewer.screenshot({path:screenshot});
      viewerChecks.push({viewport, browser:browser.version(), loaded:true, webcam:false, authenticated_profile:'fixture'});
      await viewer.close();
    }
    fs.writeFileSync(path.join(root,'viewer_checks.json'),JSON.stringify(viewerChecks,null,2));
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1});
