"""
registry.py
===========
The ModelSpec dataclass and the registry of all models wired to the
checkpoints under ./models.

To add/remove a model, edit build_registry() below (and its accuracy in
config.REF_ACCURACY).
"""

import os
from dataclasses import dataclass
from typing import Optional

import config


@dataclass
class ModelSpec:
    name: str
    kind: str                       # "torchvision" | "yolo" | "rfdetr" | "mobilenet"
    weights: str
    model_dir: str = ""             # for torchvision detectors (model.py/config.py)
    quantized: bool = False         # for mobilenet
    input_size: int = config.DET_SIZE
    acc: float = 0.0                # filled from REF_ACCURACY
    # populated during the run:
    fps: Optional[float] = None     # measured avg FPS (None until benchmarked)
    error: Optional[str] = None


def build_registry() -> list:
    specs = [
        ModelSpec("MobileNetV3-quant", "mobilenet",
                  os.path.join(config.MOBILENET, "mobilenet_v3_5Classes_PTQ.pth"),
                  quantized=True, input_size=224),
        ModelSpec("MobileNetV3", "mobilenet",
                  os.path.join(config.MOBILENET, "mobilenet_v3_5Classes.pth"),
                  input_size=224),
        ModelSpec("RetinaNet-BN", "torchvision",
                  os.path.join(config.RT_MODEL, "detection-model-rev4", "retinanetbn.pth"),
                  model_dir=os.path.join(config.RT_MODEL, "detection-model-rev4")),
        ModelSpec("FCOS", "torchvision",
                  os.path.join(config.RT_MODEL, "fcos-model", "fcos.pth"),
                  model_dir=os.path.join(config.RT_MODEL, "fcos-model")),
        ModelSpec("Faster R-CNN", "torchvision",
                  os.path.join(config.RT_MODEL, "faster-rcnn-model", "fasterrcnn.pth"),
                  model_dir=os.path.join(config.RT_MODEL, "faster-rcnn-model")),
        ModelSpec("RetinaNet-GN", "torchvision",
                  os.path.join(config.RT_MODEL, "detection-model-rev3", "retinanetgn.pth"),
                  model_dir=os.path.join(config.RT_MODEL, "detection-model-rev3")),
        ModelSpec("YOLO11x", "yolo",
                  os.path.join(config.LARGE, "weights", "yolo11_best.pt")),
        ModelSpec("YOLO26x", "yolo",
                  os.path.join(config.LARGE, "weights", "yolo26_best.pt")),
        ModelSpec("RF-DETR", "rfdetr",
                  os.path.join(config.LARGE, "weights", "rfdetr_best.pth"),
                  input_size=640),
    ]
    for s in specs:
        s.acc = config.REF_ACCURACY.get(s.name, 0.0)
    return specs
