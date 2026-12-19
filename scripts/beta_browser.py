"""Offline Playwright and Three.js smoke test. No webcam or live fit claim."""

import os
from pathlib import Path

from playwright.sync_api import sync_playwright

root = Path.cwd()
html = """<script type=importmap>{"imports":{"three":"/node_modules/three/build/three.module.js"}}</script>
<script type=module>
import * as T from 'three';
import {GLTFLoader} from '/node_modules/three/examples/jsm/loaders/GLTFLoader.js';
const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
renderer.setSize(720,420);document.body.appendChild(renderer.domElement);
const camera=new T.PerspectiveCamera(35,720/420,.01,1); camera.position.z=.21;
const scene=new T.Scene();scene.background=new T.Color(0xdddddd);
scene.add(new T.HemisphereLight(0xffffff,0xaaaaaa,2.3));
const light=new T.DirectionalLight(0xffffff,2);light.position.set(3,4,5);scene.add(light);
window.verify=async path=>{
const model=(await new GLTFLoader().loadAsync(path)).scene;
const {anchors:a,anchor_units,vto_approved}=model.userData.extras;
const vec=k=>new T.Vector3(...a[k]);
const span=vec("LeftHinge").distanceTo(vec("RightHinge"));
if(vto_approved!==false || anchor_units!="m" || !(span>.08&&span<.2))throw Error("anchors");
scene.add(model);
for(const yaw of [0,-.45,.45]){
model.rotation.y=yaw; model.scale.setScalar(.135/span);
model.position.copy(vec("NoseBridge").multiplyScalar(-model.scale.x).applyQuaternion(model.quaternion));
renderer.render(scene,camera);
if(model.localToWorld(vec("NoseBridge")).length()>1e-6||renderer.info.render.triangles<1000)throw Error("pose");
}
scene.remove(model);return renderer.info.render.triangles;
};
</script>"""
with sync_playwright() as p:
    b = p.chromium.launch(
        executable_path=os.getenv("CHROMIUM"),
        args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"],
    )
    page = b.new_page()
    page.on("pageerror", lambda e: print(e, flush=True))

    def serve(route):
        name = route.request.url.split("http://localhost/")[-1]
        if name == "":
            return route.fulfill(body=html, content_type="text/html")
        path = (root / name).resolve()
        if root in path.parents and path.is_file() and path.suffix in [".js", ".glb"]:
            return route.fulfill(path=path)
        route.abort()

    page.route("**/*", serve)
    page.goto("http://localhost/")
    page.wait_for_function('typeof window.verify==="function"', timeout=12000)
    group = os.getenv("JIGU_BROWSER_SET", "beta")
    if group not in {"beta", "imported", "imported-products", "sun", "sun-products", "unified"}:
        raise ValueError("Unknown review group")
    files = sorted((Path("output/internal-review") / group).glob("*.glb"))
    if not files:
        raise RuntimeError("No review GLBs to verify")
    for f in files:
        print(f.name, page.evaluate("path=>window.verify(path)", str(f)), flush=True)

    b.close()
