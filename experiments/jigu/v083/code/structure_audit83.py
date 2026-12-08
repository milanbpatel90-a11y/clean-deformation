from v83 import *
from collections import Counter
# Assistant visual assessment of the catalog front montage, not manufacturer chemistry or human mask labels.
VIS=['asymmetric_or_semi_rimless','thick_full_rim_prior','thin_full_rim_prior','asymmetric_or_semi_rimless','uncertain','thick_full_rim_prior','double_bridge','uncertain','thick_full_rim_prior','thick_full_rim_prior','asymmetric_or_semi_rimless','thick_full_rim_prior','thick_full_rim_prior','double_bridge','thick_full_rim_prior','thick_full_rim_prior','thin_full_rim_prior','thick_full_rim_prior','thick_full_rim_prior','thin_full_rim_prior','thin_full_rim_prior','thick_full_rim_prior','uncertain','thick_full_rim_prior','double_bridge','thick_full_rim_prior','thin_full_rim_prior','thin_full_rim_prior','thick_full_rim_prior','thick_full_rim_prior','thin_full_rim_prior','double_bridge','thick_full_rim_prior','thick_full_rim_prior','thin_full_rim_prior','asymmetric_or_semi_rimless','thick_full_rim_prior','asymmetric_or_semi_rimless','thick_full_rim_prior','asymmetric_or_semi_rimless','double_bridge','double_bridge','thick_full_rim_prior']
def main(root):
 root=Path(root);rows=[];assets=[Asset(p) for p in sorted((root/'templates').glob('*.glb'))];refs=[]
 for fn,folder in [('verified.csv','fresh'),('additional.csv','additional'),('novel.csv','novel')]:
  for r in csv.DictReader((root/fn).open()):
   if r['view_index']=='0':refs.append((r,folder))
 assert len(refs)==len(VIS)
 for (r,folder),label in zip(refs,VIS):
  p=root/folder/(r['image_id']+'.jpg');o=v81.ORIGINAL_OBSERVE(p);o['pair']=o['pair'] or v81.opaque_pair(o);oldrep=json.loads((root/'v82_report'/r['product_group'].replace('/','_')/'report.json').read_text());rec={'product':r['product_group'],'image':p.name,'source_sha256':sha(p),'visual_reference':label,'reference_status':'assistant coarse visual inspection; not independent material truth','v82_selected':oldrep.get('selected_template'),'unsupported_topology':label in ('asymmetric_or_semi_rimless','double_bridge')}
  if o['pair']:
   e=structure(o);pol=np.array([resample(p,128,True) for p in o['pair']['polys']]);a=min(assets,key=lambda a:construction_rank(a,pol,e));old=v81.CURRENT;v81.CURRENT=o;prior=min(assets,key=lambda a:v81.rank81(a,pol));v81.CURRENT=old
   rec.update(evidence=e,v81_rank_first=prior.path.stem,v83_rank_first=a.path.stem,v81_family=template_family(prior)[0],v83_family=template_family(a)[0])
  rows.append(rec)
 eligible=[r for r in rows if r['visual_reference'] in ('thin_full_rim_prior','thick_full_rim_prior') and 'v83_family' in r]
 summary={'products':len(rows),'comparable_supported':len(eligible),'prior_rank_matches':sum(r['v81_family']==r['visual_reference'] for r in eligible),'new_rank_matches':sum(r['v83_family']==r['visual_reference'] for r in eligible),'unsupported_review':sum(r['unsupported_topology'] for r in rows),'uncertain':sum(r['visual_reference']=='uncertain' for r in rows),'records':rows,'warning':'ranking-only audit on known front images; not full rerun or ground truth'};write(root/'structure_audit.json',summary);print({k:v for k,v in summary.items() if k!='records'})
if __name__=='__main__':main(Path(__file__).resolve().parents[1])
