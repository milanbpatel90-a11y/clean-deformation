// Optional: npm install gltf-validator, then node validate_gltf.cjs asset.glb report.json
const fs=require('fs'); const validator=require('gltf-validator');
(async()=>{const bytes=new Uint8Array(fs.readFileSync(process.argv[2])); const r=await validator.validateBytes(bytes,{uri:process.argv[2],maxIssues:1000});fs.writeFileSync(process.argv[3],JSON.stringify(r,null,2));process.exitCode=r.issues.numErrors?1:0;})().catch(e=>{console.error(e);process.exitCode=2;});
