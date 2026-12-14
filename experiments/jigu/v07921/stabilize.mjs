// V7.9.1: pure numeric filtering. Coordinates are video pixels, scale pixels/metre.
// Adaptive first-order (One Euro-style) cutoff, independently tuned per channel.
import {add,sub,mul,dot,norm,solvePose,blendPoints,alpha} from './fit.mjs';
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const mix=(a,b,t)=>add(mul(a,1-t),mul(b,t));
const cutoffAlpha=(dt,hz)=>1-Math.exp(-2*Math.PI*hz*dt);
const finite=a=>Array.isArray(a)&&a.every(Number.isFinite);
export function quaternion(p){ // matrix columns X,Y,Z; xyzw convention
 const [a,d,g]=p.X,[b,e,h]=p.Y,[c,f,i]=p.Z;let q;
 if(a+e+i>0){const s=2*Math.sqrt(1+a+e+i);q=[(h-f)/s,(c-g)/s,(d-b)/s,s/4]}
 else if(a>e&&a>i){const s=2*Math.sqrt(1+a-e-i);q=[s/4,(b+d)/s,(c+g)/s,(h-f)/s]}
 else if(e>i){const s=2*Math.sqrt(1+e-a-i);q=[(b+d)/s,s/4,(f+h)/s,(c-g)/s]}
 else{const s=2*Math.sqrt(1+i-a-e);q=[(c+g)/s,(f+h)/s,s/4,(d-b)/s]}
 return mul(q,1/norm(q));
}
export function axes(q){const [x,y,z,w]=q;return {X:[1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)],Y:[2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)],Z:[2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)]}}
export function angle(a,b){return 2*Math.acos(clamp(Math.abs(dot(a,b)),0,1))}
export function slerp(a,b,t){let c=dot(a,b);if(c<0){b=mul(b,-1);c=-c}c=clamp(c,0,1);if(c>.9995){const q=mix(a,b,t);return mul(q,1/norm(q))}const th=Math.acos(c),s=Math.sin(th);return add(mul(a,Math.sin((1-t)*th)/s),mul(b,Math.sin(t*th)/s))}
export const DEFAULTS={position:{min:.85,beta:0.09,max:15},rotation:{min:.65,beta:0.13,max:15},scale:{min:.55,beta:12,max:12},derivativeHz:1,maxGapMs:350,reacquireFrames:2};
// Multi-landmark bridge position: blend the landmark with a rigid eye-relative prior.
// The prior is learned from the first valid sample, in normalized face coordinates.
function rawPose(p,pd,offset,prior){const pose=solvePose(p,pd,0);const eye=mul(add(p[33],p[263]),.5);const local=[pose.X,pose.Y,pose.Z].map(a=>dot(sub(p[168],eye),a)/pose.pdPx);const ref=prior||local;const predicted=add(eye,add(add(mul(pose.X,ref[0]*pose.pdPx),mul(pose.Y,ref[1]*pose.pdPx)),mul(pose.Z,ref[2]*pose.pdPx)));return {position:mix(p[168],predicted,.45),q:quaternion(pose),logScale:Math.log(pose.scale),eyeSpan:Math.log(norm(sub(p[263],p[33]))),pdPx:pose.pdPx,prior:ref,offset,raw:pose}}
function output(s,offset){const a=axes(s.q),scale=Math.exp(s.logScale);return {...a,q:s.q,scale,pdPx:s.pdPx,position:s.position,target:add(s.position,mul(a.Z,offset*scale/1000))}}
export class Stabilizer{
 constructor(config=DEFAULTS){this.config=config;this.reset()}
 reset(){this.s=null;this.pending=null;this.last=-Infinity;this.prior=null;this.v=[[0,0,0],[0,0,0,0],0];this.prev=null;this.rejected=0;this.accepted=0}
 missing(){this.s=null;this.pending=null;this.prev=null;this.prior=null;this.v=[[0,0,0],[0,0,0,0],0];this.last=-Infinity}
 update(points,t,pd,offset){if(!Number.isFinite(t)||!Number.isFinite(offset)||Math.abs(offset)>20)throw Error('Invalid time or offset');if(t<=this.last)return {state:'duplicate',pose:null};if(t-this.last>this.config.maxGapMs&&this.s)this.missing();let r;
 try{r=rawPose(points,pd,offset,this.prior);if(!finite(r.position)||!finite(r.q)||!Number.isFinite(r.logScale))throw Error('Nonfinite pose')}catch(e){this.missing();return {state:'invalid',pose:null,reason:e.message}}
 const close=(a,b)=>norm(sub(a.position,b.position))<Math.max(12,.22*b.pdPx)&&angle(a.q,b.q)<.28&&Math.abs(a.logScale-b.logScale)<.15;
 if(!this.s){if(!this.pending||!close(r,this.pending.r)||t-this.pending.t>200){this.pending={r,t,n:1};return {state:'acquiring',pose:null}}this.pending.n++;if(this.pending.n<this.config.reacquireFrames)return {state:'acquiring',pose:null};this.s=r;this.prior=r.prior;this.prev=r;this.last=t;this.pending=null;this.accepted++;return {state:'tracking',pose:output(this.s,offset),raw:r.raw}}
 const dt=clamp((t-this.last)/1000,.005,.35);const prev=this.prev;
 // Implausible instantaneous jumps are suppressed; persistent coherent movement is reacquired.
 const jump=norm(sub(r.position,prev.position))>Math.max(22,prev.pdPx*(.28+2.8*dt))||angle(r.q,prev.q)>(.28+3*dt)||Math.abs(r.logScale-prev.logScale)>(.17+1.8*dt);
 if(jump){this.rejected++;if(this.pending&&close(r,this.pending.r)&&t-this.pending.t<200){this.missing();this.pending={r,t,n:1};return {state:'acquiring',pose:null}}this.pending={r,t,n:1};return {state:'outlier',pose:null}}
 this.pending=null;const da=cutoffAlpha(dt,this.config.derivativeHz);
 // Smooth signed velocity before taking its magnitude. Alternating noise cancels
 // instead of producing a large positive speed at high sample rates.
 const rq=dot(r.q,prev.q)<0?mul(r.q,-1):r.q;
 const vPos=mul(sub(r.position,prev.position),1/dt),vRot=mul(sub(rq,prev.q),2*180/Math.PI/dt),vScale=(r.eyeSpan-prev.eyeSpan)/dt;
 this.v=[mix(this.v[0],vPos,da),mix(this.v[1],vRot,da),this.v[2]+(vScale-this.v[2])*da];
 const speeds=[Math.max(0,norm(this.v[0])-20),Math.max(0,norm(this.v[1])-18),Math.max(0,Math.abs(this.v[2])-.16)];
 const c=[this.config.position,this.config.rotation,this.config.scale].map((o,i)=>cutoffAlpha(dt,Math.min(o.max,o.min+o.beta*speeds[i])));
 this.s={position:mix(this.s.position,r.position,c[0]),q:slerp(this.s.q,r.q,c[1]),logScale:this.s.logScale+(r.logScale-this.s.logScale)*c[2],pdPx:r.pdPx};this.prev=r;this.last=t;this.accepted++;
 return {state:'tracking',pose:output(this.s,offset),raw:r.raw};
 }
}
// Move raw facial surface to the same filtered rigid pose as the glasses; no extra mask delay.
export function alignMask(points,raw,filtered){const origin=raw.target;return points.map(p=>{const d=sub(p,origin),k=filtered.scale/raw.scale;return add(filtered.position,add(add(mul(filtered.X,dot(d,raw.X)*k),mul(filtered.Y,dot(d,raw.Y)*k)),mul(filtered.Z,dot(d,raw.Z)*k)))})}
// Exact previous V7.9 filtering path, retained as A/B baseline.
export class Baseline{constructor(){this.missing()}missing(){this.previous=null;this.last=-Infinity}update(p,t,pd,offset){try{const smooth=blendPoints(t-this.last<=350?this.previous:null,p,alpha(t-this.last));const pose=solvePose(smooth,pd,offset);this.previous=smooth;this.last=t;return {state:'tracking',pose:{...pose,q:quaternion(pose)},mask:smooth}}catch(e){this.missing();return {state:'invalid',pose:null,reason:e.message}}}}
