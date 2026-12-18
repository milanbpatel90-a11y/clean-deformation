# Jigu 11-Component — Training Report

Status: **BLOCKED — no local CUDA GPU.** No training was run and no weights
were fabricated.

## Environment facts

- `torch 2.15.0+cpu`, `torch.cuda.is_available() = False`, no `nvidia-smi`.
- ultralytics 8.4.240, opencv 5.1.0, numpy 2.5.4, Pillow 13.0.0 installed.
- A CPU smoke run (yolov8n-seg, 1 epoch, imgsz 640, 30-image subset) verified
  that the converted labels parse and train end-to-end. Full 150-epoch
  training at imgsz 1280 on CPU is not viable and was not attempted.

## Prepared artifacts

- `Jigu-11-Component-Master/` — 999 usable images (1 quarantined),
  YOLO labels, `data.yaml`, manifests, reports.
  Zip: `artifacts/jigu_master/Jigu-11-Component-Master.zip`
  SHA-256: `7578c2aba2ffaa30d06359c9eee314b9a1747aa467effed543d80344f4e39789`
- `Jigu-YOLOv8s-Seg-Training.ipynb` — Colab notebook implementing the exact
  required configuration: yolov8s-seg.pt pretrained, 11 classes, 150 epochs,
  imgsz 1280, batch 8 (reduce to 4 on T4), AMP, seed 42, patience 30,
  fliplr=0, flipud=0, mask_ratio=4, overlap_mask=True. It verifies the
  dataset integrity, asserts the checkpoint emits exactly the 11 canonical
  names, runs val+test mask mAP, computes per-component IoU/Dice on the
  held-out test split, and exports `jigu_anatomy_11_best.pt` + SHA-256s.

## Continuation procedure (exact)

1. Upload `Jigu-11-Component-Master.zip` to Colab (or Drive).
2. Run `Jigu-YOLOv8s-Seg-Training.ipynb` top-to-bottom on a GPU runtime.
3. Download `jigu_anatomy_11_best.pt`; record its SHA-256.
4. Place it at `models/jigu_anatomy_11_best.pt` in the repo.
5. Activate via `DEFIRM_YOLO_MODEL=models/jigu_anatomy_11_best.pt` (or remove
   `models/best.pt` after archiving it — it is preserved in git history).
6. Run `python scripts/jigu_master/benchmark.py --master
   data/jigu-11-component-master --weights models/jigu_anatomy_11_best.pt
   --out reports/jigu_master/benchmark_report.json --html
   Jigu-11-Component-Benchmark.html` for the independent benchmark.
7. Run the E2E product test (see BETA_READINESS_REPORT.md) and the full
   regression suite.

## Training configuration compliance

| Parameter | Required | Notebook |
|---|---|---|
| Architecture | YOLOv8s-seg | yolov8s-seg.pt |
| Classes | 11 | nc=11, canonical names |
| Epochs | 150 | EPOCHS=150 |
| Image size | 1280 | IMGSZ=1280 |
| Batch | 4–8 GPU dependent | BATCH=8 (T4 → 4) |
| Device | CUDA | device=0 |
| Patience | 30 | PATIENCE=30 |
| AMP | on | amp=True |
| Seed | 42 | SEED=42 |
| hflip/vflip | 0.0 | fliplr=0.0, flipud=0.0 |

Mask resolution: `mask_ratio=4, overlap_mask=True` preserves thin rims,
hinges and pads better than the default prototype resolution.
