# Model Selection Bundle

Self-contained package that picks the best detection/recognition model for a
deployment target (target accuracy + target FPS) using a **modified binary
search** over the models sorted by accuracy. Everything needed to run is in this
folder — scripts, weights (`.pt`/`.pth`), and test images — and all paths are
resolved relative to `model_selector.py`, so the whole folder can be copied to
another machine as a unit.

## Contents

```
model_selection_bundle/
├── model_selector.py          # MAIN entry point (run this) — argparse + glue
├── config.py                  # paths, constants, REF_ACCURACY (edit your numbers)
├── registry.py                # ModelSpec + build_registry (add/remove models)
├── loaders.py                 # per-model loaders + LOADERS (wire a new framework)
├── benchmark.py               # collect_images + measure_fps (live FPS timing)
├── scoring.py                 # compute_mspe (fallback score)
├── selection.py               # select_model + fallback (the binary search)
├── reporting.py               # report + load_acc_file (printing / CSV export)
├── README.md
├── test_images/               # 100-image test set (+ VOC .xml ground truth)
└── models/
    ├── rt_model/              # torchvision detectors: model.py + config.py + weights
    │   ├── detection-model-rev3/  (RetinaNet-GN)   retinanetgn.pth
    │   ├── detection-model-rev4/  (RetinaNet-BN)   retinanetbn.pth
    │   ├── faster-rcnn-model/     (Faster R-CNN)   fasterrcnn.pth
    │   └── fcos-model/            (FCOS)           fcos.pth
    ├── large_model/weights/   # yolo11_best.pt, yolo26_best.pt, rfdetr_best.pth
    └── mobilenetv3/           # mobilenet_v3_5Classes.pth (+ _PTQ.pth quantized)
```

The 9 models: MobileNetV3, MobileNetV3-quantized, RetinaNet-BN, RetinaNet-GN,
Faster R-CNN, FCOS, YOLO11x, YOLO26x, RF-DETR.

## Run

Use a Python environment that has `torch`, `torchvision`, `ultralytics`,
`rfdetr`, `opencv-python`, `numpy`, `Pillow` installed:

```bash
python model_selector.py --target-acc 0.40 --target-fps 15
```

`--images` defaults to `./test_images`. Override it to benchmark FPS on a
different set / different hardware:

```bash
python model_selector.py --target-acc 0.40 --target-fps 15 --images /path/to/imgs
```

Benchmark every model (no binary search) and rank by MSPE:

```bash
python model_selector.py --target-acc 0 --target-fps 0 --run-all
```

## How it works

- **FPS** is measured live: each model that gets tested runs inference over the
  whole image set on the current hardware (with warmup + CUDA sync) and reports
  average FPS. The quantized MobileNet runs on CPU (qnnpack).
- **Accuracy** is read from the `REF_ACCURACY` table in `config.py`
  (intrinsic to model+dataset, not hardware-dependent).
  **Edit those numbers** to your measured values, or pass
  `--acc-file results.csv` (columns `model,accuracy`).
- **Binary search**: sort ascending by accuracy → drop models below
  `--target-acc` → run the middle candidate; if it meets the FPS goal, record it
  and search the higher-accuracy half; if too slow, drop it and all heavier
  models and search lower. Reports the highest-accuracy model meeting both goals.
- **Fallback (MSPE)**: if no model meets both goals, rank all by the
  target-relative score `min(acc/target_acc,1) * min(fps/target_fps,1)` and
  report the closest compromise.

Results are also written to `model_selection_results.csv`.

## Notes

- FCOS/other detectors pull ImageNet `resnet*` backbone weights via torchvision
  on first run (auto-downloaded and cached) — needs internet once.
- If the `rfdetr` package is not pip-installed, set `RFDETR_SRC` to its source
  checkout: `RFDETR_SRC=/path/to/rf-detr/src python model_selector.py ...`
- `--device cpu` forces CPU; default is `cuda:0` when available.
```
