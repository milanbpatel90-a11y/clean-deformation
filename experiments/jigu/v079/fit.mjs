// Adapted from repository 21's eye/forehead/chin basis and nose-bridge anchor.
// Pixel-space weak-perspective pose; NOT a calibrated 6DoF metric camera solver.
export const add=(a,b)=>a.map((x,i)=>x+b[i]);
export const sub=(a,b)=>a.map((x,i)=>x-b[i]);
export const mul=(a,s)=>a.map(x=>x*s);
export const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
export const norm=a=>Math.hypot(...a);
export const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
export function unit(a){const n=norm(a);if(!Number.isFinite(n)||n<1e-6)throw Error('Degenerate landmark direction');return mul(a,1/n)}
export function validateFit(m){
 if(!m||m.schema!=='jigu.vto-fit/1'||m.units!=='m'||m.up!=='+Y'||m.front!=='+Z'||m.named_left!=='+X'||m.material_policy!=='preserve_gltf'||m.asset_status!=='diagnostic_only'||m.production_ready!==false)throw Error('Unsupported model contract');
 if(!Array.isArray(m.bridge_anchor_m)||m.bridge_anchor_m.length!==3||!m.bridge_anchor_m.every(Number.isFinite)||!Number.isFinite(m.front_width_mm)||m.front_width_mm<70||m.front_width_mm>200||!/^[a-f0-9]{64}$/.test(m.glb_sha256||''))throw Error('Invalid fit metadata');return m;
}
export function pixelLandmarks(lm,w,h){
 if(!Array.isArray(lm)||lm.length<478||!(w>0&&h>0))throw Error('Refined landmarks required');
 return lm.slice(0,478).map(p=>{if(!p||![p.x,p.y,p.z].every(Number.isFinite))throw Error('Invalid landmark');return [(p.x-.5)*w,(.5-p.y)*h,-p.z*w]});
}
export function solvePose(points,pdMm,offsetMm=4){
 if(!Number.isFinite(pdMm)||pdMm<45||pdMm>85)throw Error('PD must be 45–85 mm');
 if(!Number.isFinite(offsetMm)||Math.abs(offsetMm)>20)throw Error('Offset outside diagnostic range');
 // image x right, y up, z toward camera; display mirror applied to video AND GL together.
 const X=unit(sub(points[263],points[33]));
 const up=unit(sub(points[10],points[152]));
 const Z=unit(cross(X,up));const Y=unit(cross(Z,X));
 if(Z[2]<.55||dot(Z,sub(points[1],points[168]))<=0)throw Error('Pose outside supported frontal/oblique range');
 const pdVector=sub(points[473],points[468]);const pdPx=norm(pdVector);
 if(pdPx<12||dot(unit(pdVector),X)<.6)throw Error('Invalid iris geometry');
 const scale=pdPx/(pdMm/1000); // pixels per metre, independent of model width
 return {X,Y,Z,scale,pdPx,target:add(points[168],mul(Z,offsetMm*scale/1000))};
}
export function transformedPoint(p,anchor,pose){const a=mul(sub(p,anchor),pose.scale);return add(pose.target,add(add(mul(pose.X,a[0]),mul(pose.Y,a[1])),mul(pose.Z,a[2])))}
export function alpha(dtMs,tauMs=90){return 1-Math.exp(-Math.min(250,Math.max(0,dtMs))/tauMs)}
export function blendPoints(old,p,a){return old&&old.length===p.length?p.map((v,i)=>add(mul(old[i],1-a),mul(v,a))):p.map(v=>v.slice())}
// Legacy FaceMesh ordered tessellation edges are triples (a,b),(b,c),(c,a).
// Refuse unordered/changed topology rather than inventing triangles.
export function triangleIndices(edges){
 if(!Array.isArray(edges)||!edges.length||edges.length%3)throw Error('Invalid tessellation');const out=[],seen=new Set();
 for(let i=0;i<edges.length;i+=3){const e=edges.slice(i,i+3);if(e.some(a=>!Array.isArray(a)||a.length!==2||a.some(v=>!Number.isInteger(v)||v<0||v>=468)))throw Error('Bad face indices');const [[a,b],[c,d],[f,g]]=e;if(b!==c||d!==f||g!==a||new Set([a,b,d]).size!==3)throw Error('Unordered tessellation');const key=[a,b,d].sort((x,y)=>x-y).join(',');if(!seen.has(key)){out.push(a,b,d);seen.add(key)}}return out;
}
export function isFresh(last,now,maxAge=350){return Number.isFinite(last)&&now>=last&&now-last<=maxAge}
