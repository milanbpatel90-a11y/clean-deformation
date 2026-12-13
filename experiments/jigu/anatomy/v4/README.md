# Jigu V4 experimental segmentation

Open Jigu-V4-Benchmark.html for the comparison and the full test browser. Use Pad-and-hinge-review.html to inspect draft corrections. The two reports contain private catalog imagery. Do not publish them.

## Run a prediction

Use Python 3.12, the packages in requirements.txt and an appropriate PyTorch build. The measured run used torch 2.15.0+cpu, NumPy 2.3.5 and OpenCV 5.1.0.95. With a fresh environment run the following from this directory.

    python -m pip install -r requirements.txt
    python predict.py photo.jpg output.png

The output PNG contains 8-bit class IDs at original dimensions. Prediction resolution is 320 by 160. Use a centered unmirrored 2:1 photograph on a light background. ID 0 is background, 1/2 lenses, 3/4 rims, 5 bridge, 6/7 temples and 8/9 hinges. Each pair is wearer left then right. This is a PyTorch semantic network. Never put its weights in a YOLO model slot. The model does not detect nose pads.

## Annotation review

The 65 masks in candidates are separately proposed training corrections. No V2 annotations were replaced. The 57 front images use manually located pad centerlines and hinge rectangles, projected bilaterally and restricted by the photograph. The other eight have view-specific coordinates. Five angled cases leave the obscured left pad unresolved. ID 10/11 denotes left/right pad. ID 255 marks uncertainty. The geometry is approximate and may misassign hardware or omit transparent pixels. Confirm all corrections before training with them. The other eight flagged training images remain pending for side-lens visibility. All evaluation masks were held fixed. The index contains all 95 original flags.

## Model and benchmark

The baseline checkpoint base.pt initialized V4. The position grid was rebuilt for the larger size. Each of 14 CPU epochs used 626 distinct eligible training photos plus a repeat of 269 sunglasses or side views. The 73 flagged training photos and one historical rejection were excluded. The remaining flagged examples comprise three validation and 19 test photos. No new draft correction trained this model. V4 uses brightness and translation augmentation, inverse-frequency weighting to power 0.34, and AdamW. Epoch 14 gave the highest foreground mIoU on 145 unflagged validation images. All 250 products stay in their original split.

The primary test compares predictions with V2 automatic labels for 133 unflagged images from 38 held-out products. The results are developmental since errors on this split informed priorities. Choose native.csv and native_parts.csv for comparisons of both models upsampled by nearest-neighbour to original dimensions. Metrics in metrics.json and classes.csv use the V4 model grid. All mean IoUs exclude background, ignore reference IDs 10, 11 and 255, pool pixel counts, and omit classes absent in both maps. Product bootstrap intervals capture sampling variation only. Unknown labels are not proof of background. The measured latency excludes image I/O and postprocessing.

## Reproduce

Use a copy of this directory because these commands replace model outputs. Supply the unchanged private Jigu-V2.zip with the photographs and masks.

    python prepare.py ../Jigu-V2.zip
    python train.py
    python benchmark.py
    python compare.py ../Jigu-V2.zip
    python report.py
    python summary.py
    python export.py

For a GPU run, open Jigu-GPU.ipynb in a GPU Colab runtime and place Jigu-V4.zip and Jigu-V2.zip in /content. CUDA is mandatory in that notebook. Run only in a workspace approved for these images. No GPU training was executed here. The independent evaluation command below requires independently created masks and the completed CSV in the extracted blind review directory. See the instructions in Jigu-Blind-20.zip. Reviewer declarations are required and cannot be authenticated by code. The script rejects byte-equivalent pixel maps and returns class scores including missed nose pads. No independent annotations have been supplied.

    python independent.py ../Jigu-V2.zip ../Jigu-Blind-20

## Deformation integration

The opt-in adapter targets milanbpatel90-a11y/clean-deformation at 9f483ddd42442c3f417665b50463ded560a6ead7. Place adapter.py and Jigu-CPU.torchscript together in a private review worker. Use a fresh pipeline per job. Pass only confirmed frontal BGR arrays decoded identically to those the pipeline will process.

    from adapter import install
    from backend.pipeline import DeformationPipeline
    import cv2
    front = cv2.imread("front.jpg")
    pipeline = install(DeformationPipeline(), [front])
    result = pipeline.segmenter.segment(front)

The adapter uses the pipeline's existing segmenter for unconfirmed views, implausible shapes or missing bilateral evidence. Hinges are folded into the rim mask. The outputs are projected masks and uncalibrated confidence scores. No pivot coordinates are supplied. The default segmenter remains unchanged outside this worker. The existing engine may ignore requires_image_review, so keep the review worker isolated from automatic publication. Independent millimetre measurements are still required for scale.

With the repository on PYTHONPATH and its dependencies installed, run python integration_test.py ../Jigu-V2.zip. Testing used the repository's actual GlassesSegmenter fallback, front_pixel_spans and MeasurementExtractor with a minimal pipeline container. 36 of 38 confirmed front photos produced projected measurements. Two front and 114 other photos used fallback. This verifies the software interface only. The full API, mesh deformation, GLB export and try-on were not tested or deployed.
