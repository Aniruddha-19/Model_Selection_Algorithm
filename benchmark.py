"""
benchmark.py
============
Test-image collection and live FPS measurement.

Accuracy is an intrinsic, already-measured property (see config.REF_ACCURACY)
and is NOT re-measured here.  FPS depends on the deployment machine, so it is
measured live by running each model on the test images.
"""

import sys
import time

import numpy as np

from loaders import LOADERS
from config import IMAGE_EXTS


def collect_images(folder: str) -> list:
    import os
    if not os.path.isdir(folder):
        sys.exit(f"Image folder not found: {folder}")
    paths = [os.path.join(folder, f) for f in sorted(os.listdir(folder))
             if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
    if not paths:
        sys.exit(f"No images found in: {folder}")
    return paths


def measure_fps(spec, images: list, device, warmup: int = 5) -> float:
    """Load the model, benchmark it on `images`, free it, return avg FPS.

    Result is cached on the spec (spec.fps) so each model runs at most once.
    """
    if spec.fps is not None or spec.error is not None:
        return spec.fps if spec.fps is not None else 0.0

    import torch
    import cv2

    # Quantized MobileNet runs on CPU (qnnpack); everything else on `device`.
    dev = torch.device("cpu") if spec.quantized else device

    print(f"  → running [{spec.name}] on {len(images)} images (device={dev}) …")
    try:
        infer_once, handle = LOADERS[spec.kind](spec, dev)
    except Exception as e:                       # missing dep / weight / etc.
        spec.error = f"load failed: {e}"
        print(f"    [ERROR] {spec.name}: {spec.error}")
        return 0.0

    cuda = (dev.type == "cuda")

    # warmup
    first = cv2.imread(images[0])
    for _ in range(max(0, warmup)):
        if first is not None:
            infer_once(first)
    if cuda:
        torch.cuda.synchronize()

    # timed loop — pure inference time, disk I/O excluded
    latencies = []
    for p in images:
        img = cv2.imread(p)
        if img is None:
            continue
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        infer_once(img)
        if cuda:
            torch.cuda.synchronize()
        latencies.append(time.perf_counter() - t0)

    # free GPU memory before the next model is loaded
    del handle, infer_once
    if cuda:
        torch.cuda.empty_cache()

    if not latencies:
        spec.error = "no frames processed"
        return 0.0

    spec.fps = len(latencies) / float(sum(latencies))
    print(f"    [{spec.name}] avg FPS = {spec.fps:.2f}"
          f"  (avg latency {1000*np.mean(latencies):.1f} ms)")
    return spec.fps
