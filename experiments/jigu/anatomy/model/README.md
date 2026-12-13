# Jigu anatomical segmentation baseline

Experimental semantic segmentation for centered, unmirrored, 2:1 catalog photos with a light background. The CPU model has 181,352 trainable parameters and a U-Net style encoder and decoder. It uses RGB, a brightness channel and pixel coordinates. No camera angle, product ID or annotation is needed at inference. This is a standalone PyTorch model. It does not load in Ultralytics YOLO.

## Predict on Windows

Use a Python 3.12 environment. Run from the extracted directory in PowerShell. The first two installation commands need internet access.

    py -3.12 -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
    py -3.12 -m pip install numpy==2.3.5 opencv-python-headless==5.1.0.95
    py -3.12 predict.py "C:\photos\glasses.jpg" result.png

Choose a new output file. This writes one grayscale class-ID PNG resized to the original photo dimensions. Most image viewers show these low values as nearly black. The effective resolution is 192 × 96 and upsampling does not recover thin details. For direct integration, Jigu-CPU.torchscript takes an RGB tensor of shape [batch,3,96,192] with values from 0 to 255. Use area resizing, no normalization. Apply argmax over channel 1 to the returned logits. jigu.pt is a weights checkpoint for network.py.

| ID | Meaning |
|---|---|
| 0 | Background |
| 1, 2 | Wearer's left and right lenses |
| 3, 4 | Left and right rims |
| 5 | Bridge |
| 6, 7 | Left and right temples |
| 8, 9 | Left and right hinges |

The network cannot output nose pads or unknown pixels. Do not use predicted hinges to set production deformation pivots without validation.

## Reproduce the experiment

Use a separate copy because training and benchmarking replace outputs. Supply the unchanged Jigu-V2.zip containing images and masks. A masks-only archive is insufficient.

    python prepare.py ../Jigu-V2.zip
    python train.py 24
    python benchmark.py
    python report.py
    python export.py

The run used Python 3.12 on Linux with PyTorch 2.15.0+cpu, OpenCV 5.1.0 and NumPy 2.3.5. Other systems may give slightly different results. Training uses random translations, brightness changes, class-weighted cross entropy and AdamW. The model with the highest foreground validation mean IoU was selected at epoch 20. No test score was used for selection.

## Interpretation

The 1,000 source JPGs and V2 PNGs were checked against their SHA-256 values. The split keeps the 250 product IDs separate. Of 700 training photos, 73 flagged examples and one earlier gate rejection (real_000563) were excluded. Of 148 validation photos, 145 were used for checkpoint selection. Of 152 held-out photos, 133 were used for the primary benchmark. The other 19 test photos and 3 validation photos were measured separately. Review flags are preserved in index.csv.

Evaluation measures agreement with automatically generated V2 labels, including their possible mistakes. It cannot certify physical accuracy or human-level segmentation. IDs 10, 11 and 255 are ignored. No unflagged training photo has pad labels. The final test metrics pool pixel counts at model resolution before averaging component scores, excluding background and classes absent from both prediction and reference. Pixel accuracy includes background. A 1,000-resample product bootstrap estimates sampling uncertainty, excluding systematic label uncertainty. The angle-specific baseline uses the most frequent training label at each coordinate for a given supplied view. Latency measures warm batch-one model forward and argmax on four CPU threads, excluding decoding and resizing.

Open Jigu-Benchmark.html locally to browse the 152 test images. metrics.json, classes.csv, confusion.csv, history.csv and per_image.csv contain scores and counts. predictions_192x96.npz contains predicted masks keyed by ID for all validation and test photos. The benchmark report includes reduced catalog photographs and is intended for private evaluation. Source rights remain unverified for commercial use.

Before retraining, independently label a new product-separated evaluation panel with side views, sunglasses, small hinges and nose pads. Correct ambiguous labels and define visible-part priority consistently. Preserve the existing holdout and review flags.
