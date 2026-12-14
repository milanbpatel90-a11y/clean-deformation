# Jigu V8 · Folded sunglasses research build

Use the model for assisted review only. The binary mask has no left or right assignment and cannot drive 3D fitting. No production system was changed.

## Evidence

Forty-three additional folded photos (16 positive) and five external front views (three positive) were independently traced by GPT-6.3 Astra from source photos without model predictions or previous masks. Labels are AI-generated. There is no human sign-off. The seven earlier folded test references are nearest-neighbor projections of the original V7 masks. New masks use 400 × 320 normalized bridge crops. 0 means no visible separate pad, 1 means visible pad material, 255 means ignore. Class 1 is not a lens ID in this package. Transparent edges, hardware and partial occlusion remain uncertain.

The product-exclusive training set is 38 folded photos (16 positive). Four folds were used for threshold selection. Three final neural pixel classifiers were trained for 32 epochs each on all 38. Inputs include luminance, multiscale contrast, position, gradients and distances through the bridge area. The 400 × 320 crop has four times the pixels of the V7 crop. A fixed central exclusion assumes aligned photos. The unchanged V7 product check uses angled, side and folded images to reject likely molded supports at scores below 0.35.

The saved weights ran on CPU. The CUDA notebook has not been executed on a GPU. It trains the neural classifiers with CUDA and runs feature extraction and evaluation on CPU. The five original validation products are all negative. The 38 out-of-fold masks use models that omitted each corresponding product. The selection threshold came from those same folds, so 71.14% IoU is a development estimate.

The original seven test products are also a development set because the earlier color model and results informed the change to grayscale and central exclusion. Folded overlap went from 41.34% in V7 to 54.32% for V8 alone and 55.57% with the unchanged three-view check. The first color trial reached 30.23% alone and its cross-validation score was higher at 74.73%. One positive product improved markedly while the other slightly regressed. Neither run proves an improvement on unseen folded products.

Five additional products with different source hashes and product identifiers were isolated from training and threshold selection. They are front views with open temples, manually normalized by bounding box. Pooled single-view IoU was 59.41%. These results do not cover automatic alignment or the three-view check. Obtain new folded images of unrelated products with independently human-traced masks before any deformation trial. Preserve failures, score by product and evaluate transparent and tinted frames separately.

## Contents and usage

- rgb and labels contain 50 catalog crops and masks. labels/notes.csv covers the 43 new catalog traces. The other seven references come from V7. External contains five normalized open-temple crops, masks, notes and the original preprocessing code. The catalog index retains all historical rows. Only sunglasses view 3 enters neural training and evaluation.
- outputs contains out-of-fold predictions for training products and single-view predictions for the rest. combined contains the 12 validation and test outputs after the product check. baseline contains V7 outputs. results.csv and metrics.json provide counts and pooled intersection divided by union. A missing IoU means the union was empty. first contains the earlier color trial for comparison.
- Run from v8 with Python 3.12, PyTorch, NumPy, OpenCV, scikit-learn 1.8.0 and joblib 1.5.3. Load only trusted joblib files. Use python predict.py angled.jpg side.jpg folded.jpg result.png for matching, centered, unmirrored catalog photos at aspect 2:1, in that order. Output is an original-size binary PNG, only the central crop is predicted. The mask values are 0 and 1.
- In a working copy, python model.py cpu or python model.py cuda retrains. python score.py recomputes the metrics with frozen product scores. python report.py rebuilds the comparison. The optional prep.py and test_export.py require the parent directory containing the original images and previous build. Inputs needed for training and scoring are included.
- The GPU notebook takes the supplied ZIP. Select a CUDA runtime and run all cells. It checks CUDA, creates a fresh working folder and packages results. Hardware and software differences can change metrics.
