// Offline browser smoke test. No camera access and no review asset approval.
const { chromium } = require('playwright');
const fs = require('node:fs');
const path = require('node:path');
const root = path.resolve(__dirname, '../..');
const dir = path.join(root, 'output/internal-review/jigu11');
const three = path.join(root, 'node_modules/three');
const viewer = fs.readFileSync(path.join(root, 'viewer/index.html'), 'utf8');
const pose = viewer.slice(viewer.indexOf('function onResults('), viewer.indexOf('async function startTryOn('));
const files = fs.readdirSync(dir).filter(f => f.endsWith('.glb'));

async function main() {
  const browser = await chromium.launch({args:['--enable-unsafe-swiftshader']});
  try {
    const page = await browser.newPage();
    await page.route('**/*', route => {
      const name = new URL(route.request().url()).pathname.slice(1);
      if (!name) return route.fulfill({contentType:'text/html', body:
        '<script type="importmap">{"imports":{"three":"/build/three.module.js"}}</script>'});
      if (files.includes(name)) return route.fulfill({path:path.join(dir,name)});
      const file = path.resolve(three,name);
      if (!file.startsWith(three+path.sep) || !name.endsWith('.js')) return route.abort();
      return route.fulfill({path:file,contentType:'text/javascript'});
    });
    await page.goto('http://localhost/');
    await page.addScriptTag({content:pose});
    const results = await page.evaluate(async files => {
      window.THREE = await import('three');
      const {GLTFLoader} = await import('/examples/jsm/loaders/GLTFLoader.js');
      window.camera = new THREE.PerspectiveCamera(45, 4/3, .01, 10);
      camera.position.z = .35;
      window.overlayStatus = {};
      window.isTryOnActive = true;
      const renderer = new THREE.WebGLRenderer();
      renderer.setSize(400,300);
      const face = [];
      for (const [i,x,y] of [[168,.5,.5],[234,.3,.5],[454,.7,.5],[10,.5,.2],[152,.5,.8]])
        face[i] = {x,y,z:0};
      const track = () => onResults({multiFaceLandmarks:[face]});
      const rows = [];
      for (const file of files) {
        const {scene} = await new GLTFLoader().loadAsync('/'+file);
        scene.add(new THREE.HemisphereLight(0xffffff,0xffffff,2));
        renderer.render(scene,camera);
        const payload = scene.userData.extras ?? scene.userData;
        if (!renderer.info.render.triangles || payload.vto_approved !== false) throw Error(file);
        window.currentModel = scene;
        track();
        if (scene.visible || tryOnAnchors(scene)) throw Error('review gate '+file);
        rows.push([file,renderer.info.render.triangles]);
      }
      window.currentModel = new THREE.Group();
      currentModel.userData = {vto_approved:true,anchor_units:'m',
        anchors:{LeftHinge:[-.07,0,0],RightHinge:[.07,0,0],NoseBridge:[0,0,0]}};
      for (const z of [0,.13,-.13]) {
        face[454].z=z;
        track();
        if (!currentModel.visible || currentModel.position.distanceTo(mapLandmark(face[168]))>1e-7)
          throw Error('synthetic pose');
      }
      onResults({multiFaceLandmarks:[]});
      if (currentModel.visible) throw Error('tracking loss');
      track();
      if (!currentModel.visible) throw Error('reacquisition');
      return rows;
    }, files);
    if (!results.length) throw Error('No review files');
    console.log(browser.version(), results, 'synthetic tracking passed');
  } finally {
    await browser.close();
  }
}
main().catch(err => {console.error(err); process.exitCode=1});
