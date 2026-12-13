from data import *
import json,zipfile
s=json.loads((root/'metrics.json').read_text())
test=s['test']
text=f"""# Jigu V5 · Front-view nose pads

Private research build. Original V2 and V4 files remain unchanged. Review every output before use for geometry, measurements or commercial training.

## Results

The specialist ran 36 epochs on CPU with AdamW, weighted binary cross entropy and Dice loss. Epoch {s['epoch']} was selected using only validation products. Probability threshold {s['threshold']}, grayscale stop level {s['barrier']}. Scores count left and right as distinct labels and pool pixels across all products, including errors on negative images. V4 alone cannot emit pad IDs. Metrics below cover pads only.

| Partition | Products | Positive photos found | False alarms | Left IoU | Right IoU | Pooled IoU | Dice |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for name in ['val','test','test_eyeglasses','test_sunglasses']:
 d=s[name]
 def fmt(k,v='iou'):return format(d[k][v],'.2%') if k in d else 'n/a'
 text+=f"| {name} | {d['n']} | {d['TP']} of {d['TP']+d['FN']} | {d['FP']} of {d['TN']+d['FP']} | {fmt('left')} | {fmt('right')} | {fmt('both')} | {fmt('both','dice')} |\n"
text+="""
Presence means any surviving predicted pad pixel in a photo. It does not establish that both pads or boundaries are correct. Pixel comparison uses original-size nearest-neighbor projections, with no background credit. All independent labels fit inside the measured crop. See scores.csv for counts and metrics.json for each validation setting and category. This is a small same-catalog comparison against AI, with no human certification. Category groups without reference positives cannot establish sensitivity.

## Inputs and annotations

The original index contains 1,000 photos. Only view 0 of each product is processed. All 250 original front JPEGs are in photos, keyed to source_sha256 in index.csv. Product assignments stay fixed. The remaining 750 angled, side and folded views are outside this model’s scope.

- Training has 66 positive and 108 negative products. real_000093 is excluded as ambiguous. The 66 positive guides were marked visually on source crops. Symmetric tapered regions and intensity filtering approximate the exposed material, with uncertain edge pixels ignored. Nine extra positives beyond the previous 57 flagged photos are included. Alignment, shape, transparent hardware, shadows and asymmetric supports still need human correction. These are weak labels.
- The separate GPT-6.3 Astra Ultra pass used source photos and split information without earlier masks or predictions. Its 40 individual contours cover 4 positive validation and 16 positive test products. Check blindpads/notes.csv for 10 uncertain cases. real_000937 is provisionally negative. Integrated molded supports are excluded. No human verified these references.
- annotations contains native-size pad-only reference PNGs. Training labels are projected from 160 × 128 crops, while validation and test contours were drawn separately and rasterized at native resolution. Outside the central area no objects were labeled. y holds the actual training masks. rgb holds the exact source crops. blindpads holds the independent originals.
- proposals contains native-size pad-only model predictions on all 250 products, including in-sample examples. fused contains the frozen V4 output with the new pads overlaid. V4 errors can persist elsewhere. manifest.csv preserves review information. Do not use proposals or fused outputs as verified training labels.
- 0 means no pad in pad-only PNGs. 10 is wearer left (image right), 11 wearer right (image left), 255 ignored. In fused files 0 is background, 1/2 lenses, 3/4 rims, 5 bridge, 6/7 temples, 8/9 hinges and 10/11 pads. Paired classes are wearer left then wearer right.

## Inference

Use only unmirrored, centered, straight-on 2:1 product images on light catalog backgrounds. The caller must verify the view. The model uses the horizontal centerline for side assignment. It does not infer orientation. Lens occlusion, clear rims, dark pads and nonstandard lighting can defeat the brightness filter.

Run from this directory in an isolated environment with Python 3.12. The run used PyTorch 2.15 CPU and OpenCV 5.1.

```sh
python -m pip install -r requirements.txt
python predict.py photos/real_000853.jpg example.png --confirmed-front
```

For a review worker, import Segmenter from predict and call segment(bgr, confirmed_front=True) on its instance. Returns indexed labels, two boolean pad masks, and requires_image_review. No automatic deformation, deployment or production checkpoint replacement is enabled.

## Reproduce in a working copy

```sh
python annotate.py
python prepare.py photos
python train.py
FINAL=1 python evaluate.py 6 12 18 24 30 36
python review.py
python verify.py
```

The environment variable syntax above is for Bash. Use python train.py cuda for a CUDA-enabled Torch environment. Hardware and library versions may change results. Repeated tuning against this test set would compromise its independence. For the next benchmark, obtain human outlines on new products including sunglasses and occluded views.
"""
(root/'README.md').write_text(text)
paths=[p for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ['fast.py','fast.log','landmarks.txt','val.jpg']]
assert len(list((root/'fused').glob('*.png')))==250
with zipfile.ZipFile(root.parent/'Jigu-Nosepad-V5.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for p in paths:z.write(p,'Jigu-V5/'+str(p.relative_to(root)))
 z.write(root.parent/'Jigu-Nosepad-Review.html','Jigu-V5/Review.html')
with zipfile.ZipFile(root.parent/'Jigu-Nosepad-V5.zip') as z:assert z.testzip() is None
