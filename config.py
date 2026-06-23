"""
config.py
=========
Paths, numeric constants and the per-model REFERENCE ACCURACY table.

Everything is resolved relative to THIS file, so the whole folder
(scripts + .pt/.pth + test images) can be moved/copied anywhere as a unit.

EDIT REF_ACCURACY below with your measured numbers.
"""

import os

# ──────────────────────────────────────────────────────────────────────────────
#  Paths
# ──────────────────────────────────────────────────────────────────────────────
HERE      = os.path.dirname(os.path.abspath(__file__))
MODELS    = os.path.join(HERE, "models")
RT_MODEL  = os.path.join(MODELS, "rt_model")
LARGE     = os.path.join(MODELS, "large_model")
MOBILENET = os.path.join(MODELS, "mobilenetv3")

# RF-DETR source — only needed if the `rfdetr` package is NOT pip-installed in
# your environment. Falls back to the original checkout if present.
RFDETR_SRC = os.environ.get(
    "RFDETR_SRC",
    "/home/aniruddha/aniruddha_large_model/rfdetr_slf_pipeline/rf-detr/src")

DEFAULT_IMAGES = os.path.join(HERE, "test_images")

DET_NUM_CLASSES = 6   # __background__ + 5 SLF classes (rt_model/*/config.py)
RFDETR_NUM_CLASSES = 6
DET_SIZE = 640        # inference resolution for the torchvision detectors

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

# ──────────────────────────────────────────────────────────────────────────────
#  REFERENCE ACCURACY  ───  EDIT THESE WITH YOUR MEASURED NUMBERS
# ──────────────────────────────────────────────────────────────────────────────
# These are the per-model accuracy values used both to SORT the models and to
# decide which ones clear the --target-acc bar.  Replace the placeholders with
# your real numbers (e.g. from overall_summary.csv / map50_95_all7.xlsx).  Use a
# single consistent metric across all rows (e.g. mAP@0.5, or mAP@0.5:0.95, or
# the metric you report in the paper).  Override at runtime with --acc-file
# (a JSON or CSV mapping model-name -> accuracy).
REF_ACCURACY = {
    "MobileNetV3-quant": 0.30,   # TODO: replace with measured value
    "MobileNetV3":       0.33,   # TODO
    "RetinaNet-BN":      0.38,   # TODO
    "FCOS":              0.40,   # TODO
    "Faster R-CNN":      0.42,   # TODO
    "RetinaNet-GN":      0.44,   # TODO
    "YOLO11x":           0.50,   # TODO
    "YOLO26x":           0.52,   # TODO
    "RF-DETR":           0.55,   # TODO
}
