#!/usr/bin/env python3
"""
model_selector.py
=================
Pick the best detection/recognition model for a deployment target using a
*modified binary search* over models sorted ascending by accuracy.

This is the MAIN entry point.  The actual work lives in focused modules so each
piece is easy to find and edit:

    config.py      paths, constants, REF_ACCURACY table  (edit your numbers here)
    registry.py    ModelSpec + build_registry            (add/remove models here)
    loaders.py     per-model loaders + LOADERS           (wire a new framework here)
    benchmark.py   collect_images + measure_fps          (FPS timing)
    scoring.py     compute_mspe                          (fallback score)
    selection.py   select_model + _fallback              (the binary search)
    reporting.py   report + load_acc_file                (printing / CSV export)

The user supplies:
  * --target-acc   : minimum acceptable accuracy  (same unit as REF_ACCURACY)
  * --target-fps   : minimum acceptable frame-rate (frames / second)
  * --images       : a folder of test images (e.g. the 100-image test set)

Models handled (all wired to the checkpoints under ./models):
    MobileNetV3, MobileNetV3-quantized, RetinaNet-BN, RetinaNet-GN,
    Faster R-CNN, FCOS, YOLO11x, YOLO26x, RF-DETR

------------------------------------------------------------------------------
USAGE
------------------------------------------------------------------------------
    python model_selector.py --target-acc 0.40 --target-fps 15 \
        --images /home/aniruddha/frameRate/test_data

    # benchmark every model (no binary search) – useful to sanity-check
    python model_selector.py --target-acc 0 --target-fps 0 --run-all
"""

import argparse

import config
from registry import build_registry
from benchmark import collect_images, measure_fps
from scoring import compute_mspe
from selection import select_model
from reporting import report, load_acc_file


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-acc", type=float, required=True,
                    help="Minimum acceptable accuracy (same unit as REF_ACCURACY)")
    ap.add_argument("--target-fps", type=float, required=True,
                    help="Minimum acceptable frames per second")
    ap.add_argument("--images", default=config.DEFAULT_IMAGES,
                    help=f"Folder of test images (default: {config.DEFAULT_IMAGES})")
    ap.add_argument("--device", default=None,
                    help="cuda:0 / cpu (default: cuda if available)")
    ap.add_argument("--warmup", type=int, default=5, help="Warmup iters per model")
    ap.add_argument("--acc-file", default=None,
                    help="JSON/CSV overriding REF_ACCURACY (model -> accuracy)")
    ap.add_argument("--run-all", action="store_true",
                    help="Benchmark every model (skip binary search) and rank by MSPE")
    ap.add_argument("--out-csv", default="model_selection_results.csv",
                    help="Where to write the detailed results table")
    args = ap.parse_args()

    import torch
    device = torch.device(args.device) if args.device else \
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.acc_file:
        config.REF_ACCURACY.update(load_acc_file(args.acc_file))

    specs = build_registry()
    images = collect_images(args.images)

    print(f"Device     : {device}")
    print(f"Test images: {len(images)} from {args.images}")
    print(f"Target acc : {args.target_acc}   Target FPS: {args.target_fps}")

    if args.run_all:
        for s in sorted(specs, key=lambda x: x.acc):
            measure_fps(s, images, device, args.warmup)
        scores = compute_mspe(specs, args.target_acc, args.target_fps)
        chosen = None
        if scores:
            best_name = min(scores, key=scores.get)
            chosen = next(s for s in specs if s.name == best_name)
        report(chosen, "best MSPE (--run-all)", scores, specs,
               args.target_acc, args.target_fps, args.out_csv)
        return

    chosen, status, scores = select_model(
        specs, images, args.target_acc, args.target_fps, device, args.warmup)
    report(chosen, status, scores, specs,
           args.target_acc, args.target_fps, args.out_csv)


if __name__ == "__main__":
    main()
