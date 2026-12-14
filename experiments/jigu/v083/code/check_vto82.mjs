import {readFileSync,readdirSync,existsSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {resolve,join} from 'node:path';
import {pathToFileURL} from 'node:url';
const root=resolve(process.argv[2]||'.'),tracker=resolve(process.argv[3]||'tracking_v792');
const {validateFit}=await import(pathToFileURL(join(tracker,'fit.mjs')).href);
const report=[];
for(const d of readdirSync(join(root,'v82_report'),{withFileTypes:true}).filter(d=>d.isDirectory())){
 const dir=join(root,'v82_report',d.name);if(!existsSync(join(dir,'diagnostic.fit.json')))continue;
 const r=JSON.parse(readFileSync(join(dir,'report.json'),'utf8'));if(r.status!=='diagnostic_export')throw Error('rejected product has export');
 const m=JSON.parse(readFileSync(join(dir,'diagnostic.fit.json'),'utf8'));validateFit(m);
 const b=readFileSync(join(dir,'diagnostic.glb'));if(createHash('sha256').update(b).digest('hex')!==m.glb_sha256)throw Error('hash mismatch');const j=JSON.parse(b.subarray(20,20+b.readUInt32LE(12)).toString());const n=j.nodes.find(n=>n.name===m.bridge_anchor_node);if(!n||n.translation.some((x,i)=>Math.abs(x-m.bridge_anchor_m[i])>1e-6))throw Error('anchor mismatch');report.push({product:d.name,contract:'pass',checksum:'pass',anchor:'pass'});
}
console.log(JSON.stringify({validated:report.length,actual_browser_tested:false,report},null,2));
