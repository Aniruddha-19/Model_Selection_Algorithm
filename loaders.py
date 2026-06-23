"""
loaders.py
==========
Model loaders → each returns an `infer_once(bgr_image)` closure + the model
handle (so we can free it afterwards).  Heavy imports are done lazily, per
model, so importing this module stays cheap and you only pay for the framework
of the model you actually run.

To add a new model family: write a load_<kind>() loader and register it in
LOADERS at the bottom.
"""

import os
import sys

import numpy as np

import config


def _load_module(name: str, path: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_torchvision(spec, device):
    """RetinaNet (BN/GN), Faster R-CNN, FCOS — torchvision detectors."""
    import torch
    import cv2

    sys.path.insert(0, spec.model_dir)
    try:
        cfg = _load_module("config", os.path.join(spec.model_dir, "config.py"))
        mm = _load_module("model", os.path.join(spec.model_dir, "model.py"))
        num_classes = getattr(cfg, "NUM_CLASSES", config.DET_NUM_CLASSES)
        model = mm.create_model(num_classes=num_classes)

        ckpt = torch.load(spec.weights, map_location=device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        keys = set(model.state_dict().keys())
        model.load_state_dict({k: v for k, v in state.items() if k in keys}, strict=False)
        model.to(device).eval()
    finally:
        sys.path.pop(0)

    size = spec.input_size

    def infer_once(bgr):
        resized = cv2.resize(bgr, (size, size))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).unsqueeze(0).to(device)
        with torch.no_grad():
            model(t)

    return infer_once, model


def load_yolo(spec, device):
    from ultralytics import YOLO
    import torch  # noqa: F401  (used for device check elsewhere)
    model = YOLO(spec.weights)
    dev = "cpu" if str(device) == "cpu" else str(device).replace("cuda:", "")
    size = spec.input_size

    def infer_once(bgr):
        model.predict(source=bgr, imgsz=size, conf=0.25, iou=0.45,
                      device=dev, max_det=300, verbose=False)

    return infer_once, model


def load_rfdetr(spec, device):
    import torch
    if config.RFDETR_SRC not in sys.path and os.path.isdir(config.RFDETR_SRC):
        sys.path.insert(0, config.RFDETR_SRC)
    from rfdetr import RFDETRLarge
    import cv2

    model = RFDETRLarge(num_classes=config.RFDETR_NUM_CLASSES)
    ckpt = torch.load(spec.weights, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    if any(k.startswith("module.") for k in state):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model.model.model.load_state_dict(state, strict=True)
    model.model.model.eval()

    def infer_once(bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            model.predict(rgb, threshold=0.25)

    return infer_once, model


def load_mobilenet(spec, device):
    import torch
    import torch.nn as nn
    import torchvision.transforms as T
    from torchvision.models import mobilenet_v3_large
    from PIL import Image
    import cv2

    if spec.quantized:
        torch.backends.quantized.engine = "qnnpack"

    state = torch.load(spec.weights, map_location=device, weights_only=False)
    if spec.quantized:
        state = {k: v for k, v in state.items() if "fake_quant" not in k}

    model = mobilenet_v3_large(weights=None)
    in_f = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_f, 5)   # 5 SLF classes
    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    preprocess = T.Compose([
        T.Resize(256), T.CenterCrop(224), T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def infer_once(bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = preprocess(Image.fromarray(rgb)).unsqueeze(0).to(device)
        with torch.no_grad():
            model(t)

    return infer_once, model


LOADERS = {
    "torchvision": load_torchvision,
    "yolo":        load_yolo,
    "rfdetr":      load_rfdetr,
    "mobilenet":   load_mobilenet,
}
