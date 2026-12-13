"""Compare pre-confirmation estimates with withheld physical readings. No values feed inference."""
import csv,sys,json,math
from pathlib import Path
from statistics import mean
fields=['frame_width','lens_width','lens_height','bridge_width','temple_length']
def evaluate(trials,measurements):
    photos=json.loads(Path(trials).read_text())
    refs=list(csv.DictReader(Path(measurements).open(encoding='utf-8-sig')))
    by_product={r['product']:r for r in photos}
    if not refs or len(by_product)!=len(photos) or len(set(r['product'] for r in refs))!=len(refs):
        raise ValueError('Provide nonempty, unique product records')
    scores=[]
    for ref in refs:
        if not all(ref[k].strip() for k in ('product','operator','instrument','photo_set')):raise ValueError('Incomplete provenance')
        item=by_product[ref['product']]
        if ref['photo_set']!='|'.join(item['hashes']):raise ValueError('Photo set mismatch')
        if 'estimates' not in item:continue
        errors={}
        for k in fields:
            actual=float(ref[k])
            pred=float(item['estimates'][k])
            if not all(math.isfinite(v) and v>0 for v in (actual,pred)):raise ValueError('Invalid dimension')
            errors[k]=abs(pred-actual)
        scores.append(dict(product=item['product'],absolute_errors_mm=errors))
    return dict(products=len(photos),measured=len(refs),scored=len(scores),generated=sum(r['generated'] for r in photos),
                mae_mm={k:mean(s['absolute_errors_mm'][k] for s in scores) for k in fields} if scores else {},rows=scores)
if __name__=='__main__':print(json.dumps(evaluate(*sys.argv[1:]),indent=2))
