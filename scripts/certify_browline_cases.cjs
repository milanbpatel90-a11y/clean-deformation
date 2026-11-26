// Final format gate on the exact bytes from the Python geometry sweep.
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const validator = require(path.resolve('output/gltf-validation/node_modules/gltf-validator'));
const report = 'reports/production_hardening_phase2/browline_certification.json';

async function main() {
  const rows = JSON.parse(fs.readFileSync(report));
  for (const [name, row] of Object.entries(rows)) {
    if (!row.validated_binary_sha256) continue;
    const bytes = fs.readFileSync(path.join('output/phase2-certification', name+'.glb'));
    const digest = crypto.createHash('sha256').update(bytes).digest('hex');
    if (digest !== row.validated_binary_sha256) throw new Error('Stale review export '+name);
    const {issues, validatorVersion} = await validator.validateBytes(new Uint8Array(bytes));
    row.khronos = {version:validatorVersion, errors:issues.numErrors, warnings:issues.numWarnings};
    row.certified = issues.numErrors === 0 && row.normal_check === true &&
      row.stage_quality?.passed === true && !!row.release_measurements;
  }
  fs.writeFileSync(report, JSON.stringify(rows,null,2)+'\n');
}

main().catch(err=>{ console.error(err); process.exitCode=1; });
