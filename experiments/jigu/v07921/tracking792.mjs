// V7.9.2 candidate. Keep V7.9 and V7.9.1 as immutable comparators.
import {Stabilizer,Baseline,DEFAULTS,quaternion,axes,slerp,alignMask} from './stabilize.mjs';
import {solvePose,add,sub,mul,dot} from './fit.mjs';
export const TUNING={...DEFAULTS,position:{min:.42,beta:.12,max:15},rotation:{min:.52,beta:.15,max:15},scale:{...DEFAULTS.scale}};
export class Candidate extends Stabilizer{constructor(){super(TUNING)}}
export const MODES=['baseline','adaptive','candidate'];
export class ParallelTrackers{
 constructor(){this.reset()}
 reset(){this.trackers={baseline:new Baseline(),adaptive:new Stabilizer(),candidate:new Candidate()}}
 missing(){Object.values(this.trackers).forEach(x=>x.missing())}
 update(points,t,pd,offset){let raw=null;try{const p=solvePose(points,pd,offset);raw={...p,q:quaternion(p)}}catch{}const result={};for(const mode of MODES)result[mode]=this.trackers[mode].update(points,t,pd,offset);return {raw,result}}
}
// Keep video/native projection unchanged; inference canvas keeps its aspect ratio.
export function inferenceSize(w,h,maxH){if(!(w>0&&h>0&&maxH>0))throw Error('Invalid resolution');const k=Math.min(1,maxH/h);return [Math.max(1,Math.round(w*k)),Math.max(1,Math.round(h*k))]}
// Convert mask into pose-local coordinates. Interpolated display uses the SAME
// rigid transform for both mask and glasses, preserving their relative position.
export function localMask(surface,p){const out=new Float32Array(468*3);for(let i=0;i<468;i++){const d=sub(surface[i],p.target);out[3*i]=dot(d,p.X)/p.scale;out[3*i+1]=dot(d,p.Y)/p.scale;out[3*i+2]=dot(d,p.Z)/p.scale}return out}
export function worldMask(local,p,out=new Float32Array(468*3)){for(let i=0;i<468;i++){const a=local[3*i]*p.scale,b=local[3*i+1]*p.scale,c=local[3*i+2]*p.scale;for(let j=0;j<3;j++)out[3*i+j]=p.target[j]+p.X[j]*a+p.Y[j]*b+p.Z[j]*c}return out}
export function interpolatePose(a,b,t){const q=slerp(a.q,b.q,t),scale=Math.exp(Math.log(a.scale)*(1-t)+Math.log(b.scale)*t);return {...axes(q),q,scale,target:add(mul(a.target,1-t),mul(b.target,t))}}
export class DisplayBlend{
 constructor(){this.clear()}
 clear(){this.from=null;this.to=null;this.start=0;this.duration=0}
 sample(t){if(!this.to)return null;const f=this.duration?Math.max(0,Math.min(1,(t-this.start)/this.duration)):1;if(f===1)return this.to;const pose=interpolatePose(this.from.pose,this.to.pose,f);let local=this.to.local;if(local&&this.from.local){local=new Float32Array(local.length);for(let i=0;i<local.length;i++)local[i]=this.from.local[i]*(1-f)+this.to.local[i]*f}return {pose,local}}
 push(result,points,t,enabled=true){const pose=result.pose;if(!pose)return;const surface=result.mask||alignMask(points,result.raw,pose);const next={pose,local:localMask(surface,pose)};const current=this.sample(t),gap=t-this.start;this.from=current||next;this.to=next;this.start=t;this.duration=enabled&&current?Math.max(12,Math.min(35,gap*.55)):0}
}
