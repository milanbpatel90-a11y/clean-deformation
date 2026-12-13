# Jigu V9 · Folded sunglasses research candidate

V9 is a CPU-trained ensemble for separate nose-pad material on centered catalog products. Do not feed its research masks directly to deformation. There is no left/right assignment or independent human certification. No deployment was made.

## Changes and limits

The 400 by 320 pixel classifier adds multiscale shape, texture and color cues, negatives near pad and rim edges, tint augmentation and central bridge exclusion. It was trained on 38 products. Four product-disjoint folds choose the threshold. Full training uses three initializations for 26 epochs each. The existing V7 three-view product check remains frozen. Out-of-fold predictions are single-view. In the selected photo real_000604, both V8 models, V9 and the AI reference contain zero pixels. Its IoU is undefined.

- Reused folded sunglasses development set, 7 products including 2 positives. Gated IoU went from 55.84% for V8 CUDA to 71.62% for V9 CPU. The corresponding ungated V9 score is 64.89%. The additional five validation products have no visible pads. No improvement claim on new folded sunglasses is supported yet.
- Five previously evaluated external open-temple products. Single-view IoU declined from 59.96% to 57.06%. Keep V8 available. This comparison mixes hardware and algorithm changes.
- 63 additional folded eyeglasses held out from V9 neural training. An independent AI pass traced 36 pads across 18 positives. Single-view IoU 29.52%, with 19 false positives and one miss. Applying the existing product check gives 39.84% with two false positives and two misses. These are other catalog products, not new sunglasses. The gate was evaluated separately after examining the single-view results. Results are exploratory and all references are AI labels.
- Training out-of-fold IoU is 71.56% with one false positive. Threshold selection used these folds. No 85% target or human validation claim. IoU pools intersection and union pixels, excluding 255. A correct absence adds zero to both.

## Review

Open the separately supplied offline HTML or regenerate using python human.py. There are 118 crops. Begin without exposure to predictions. Mark visible material only. Save each outline or record absence or uncertainty. Export before closing. Resume from an earlier JSON to continue. Use python human.py jigu-review.json new_directory to convert to PNGs and calculate scores. Unsure entries are ignored. This tool cannot verify reviewer independence. Keep exports from different reviewers separate. No human records are included.

comparison.csv uses single-view eyeglasses results. transfer_gated.csv reports the extra three-view evaluation, with intersection and union. The folders transfer_labels and transfer contain the 63 AI masks and source crops. The original 55 sunglasses labels, earlier predictions and current outputs are included. The historical index covers 1000 photos. Do not treat a training prediction as ground truth.

## Running

Use Python 3.12, torch, numpy, opencv-python-headless, joblib and scikit-learn 1.8.0. Load only trusted model files. From v9 run python predict.py angled.jpg side.jpg folded.jpg new_mask.png on matching, unmirrored 2:1 catalog views. Output values 0/1 describe the folded view only. The files folded.pt and gate.joblib must stay together.

Use python model.py cpu or python model.py cuda then python score.py in a working copy. The standalone GPU notebook embeds the 55 sunglasses crops. It does not run the separate eyeglasses experiment. To reproduce single-view transfer run python transfer.py then python compare.py. Original-source reconstruction and test_export.py require the parent images folder. gate_test.py uses earlier v6/crops for the three-view eyeglasses evaluation.
