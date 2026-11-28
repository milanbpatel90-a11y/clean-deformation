// Replay analytic landmarks through the actual viewer's pose handler without camera access.
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const THREE = require(path.resolve('output/gltf-validation/node_modules/three'));
const html = fs.readFileSync('viewer/index.html','utf8');
const pose = html.slice(html.indexOf('function onResults('),html.indexOf('function mapLandmark('));
const anchors = html.slice(html.indexOf('function tryOnAnchors('),html.indexOf('async function startTryOn('));
const model = new THREE.Object3D();
model.userData={extras:{anchor_units:'m',vto_approved:true,anchors:{NoseBridge:[0,.01,0],LeftHinge:[-.07,0,0],RightHinge:[.07,0,0]}}};
const ctx = vm.createContext({THREE,currentModel:model,isTryOnActive:true,overlayStatus:{},mapLandmark:p=>p.clone()});
vm.runInContext(pose+anchors,ctx);
const results=[];
for(const [yaw,pitch,scale] of [[0,0,1],[-.4,0,.9],[.4,0,1.1],[0,.25,.85],[0,-.25,1.15]]){
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(pitch,yaw,0,'YXZ'));
  const shift = new THREE.Vector3(.12,.23,-.04);
  const project = xyz => new THREE.Vector3(...xyz).applyQuaternion(q).multiplyScalar(scale).add(shift);
  const lm = [];
  for(const [i,pt] of [[168,[0,.01,0]],[234,[-.07,0,0]],[454,[.07,0,0]],[10,[0,.1,0]],[152,[0,-.1,0]]])lm[i]=project(pt);
  ctx.onResults({multiFaceLandmarks:[lm]});
  model.updateMatrixWorld();
  const error=model.localToWorld(new THREE.Vector3(0,.01,0)).distanceTo(lm[168]);
  if(!model.visible || error>1e-8 || model.quaternion.angleTo(q)>1e-6)throw Error('Pose mismatch');
  results.push({yaw,pitch,scale,anchor_error:error,rotation_error:model.quaternion.angleTo(q)});
}
ctx.onResults({multiFaceLandmarks:[]});
if(model.visible)throw Error('Stale model after tracking loss');
ctx.onResults({multiFaceLandmarks:[[]]});
if(model.visible)throw Error('Incomplete landmarks rendered');
fs.writeFileSync('reports/production_hardening_phase3/synthetic_tracking.json',JSON.stringify({source:'analytic synthetic landmarks',results,lost_pose_hidden:true},null,2));
