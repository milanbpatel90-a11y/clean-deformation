// Run the viewer's actual pose functions against analytic landmarks without a camera.
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const THREE = require('three');

const html = readFileSync(path.join(__dirname, '../viewer/index.html'), 'utf8');
const start = html.indexOf('function onResults(');
const end = html.indexOf('async function startTryOn(', start);
assert.ok(start >= 0 && end > start, 'Viewer tracking functions missing');
const model = new THREE.Group();
const anchors = {LeftHinge: [-.07, 0, 0], RightHinge: [.07, 0, 0], NoseBridge: [.002, .004, .008]};
model.userData = {vto_approved: true, anchor_units: 'm', anchors};
const {onResults, mapLandmark} = vm.runInNewContext(
  html.slice(start, end) + '\n({onResults, mapLandmark})',
  {THREE, currentModel: model, camera: {fov: 45, aspect: 4/3}, overlayStatus: {}, isTryOnActive: true}
);
const face = [];
face[168] = {x: .51, y: .53, z: -.05};
face[234] = {x: .3, y: .5, z: 0};
face[454] = {x: .7, y: .5, z: 0};
face[10] = {x: .5, y: .2, z: 0};
face[152] = {x: .5, y: .8, z: 0};
const track = () => onResults({multiFaceLandmarks: [face]});
for (const z of [0, .13, -.13]) {
  face[454].z = z;
  track();
  assert.equal(model.visible, true);
  const bridge = model.localToWorld(new THREE.Vector3(...anchors.NoseBridge));
  assert.ok(bridge.distanceTo(mapLandmark(face[168])) < 1e-8, 'Bridge drift');
  const span = new THREE.Vector3(...anchors.RightHinge).sub(new THREE.Vector3(...anchors.LeftHinge));
  span.multiplyScalar(model.scale.x).applyQuaternion(model.quaternion);
  assert.ok(span.distanceTo(mapLandmark(face[454]).sub(mapLandmark(face[234]))) < 1e-8);
}
onResults({multiFaceLandmarks: []});
assert.equal(model.visible, false);
track();
assert.equal(model.visible, true);
model.userData.vto_approved = false;
track();
assert.equal(model.visible, false);
model.userData.vto_approved = true;
face[168].x = NaN;
track();
assert.equal(model.visible, false);
