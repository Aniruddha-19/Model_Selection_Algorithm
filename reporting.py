"""
reporting.py
============
Result printing / CSV export, plus the optional accuracy-override file loader.
"""

import csv


def load_acc_file(path):
    """Load a JSON or CSV mapping model-name -> accuracy (overrides REF_ACCURACY)."""
    import json
    if path.lower().endswith(".json"):
        with open(path) as f:
            return {k: float(v) for k, v in json.load(f).items()}
    # else assume CSV with header: model,accuracy
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            # accept "model"/"name" and "accuracy"/"acc"/"mAP"
            name = row.get("model") or row.get("name")
            acc = row.get("accuracy") or row.get("acc") or row.get("mAP")
            if name and acc not in (None, ""):
                out[name] = float(acc)
    return out


def report(chosen, status, scores, specs, target_acc, target_fps, out_csv):
    print("\n" + "=" * 70)
    print("  RESULT")
    print("=" * 70)
    if chosen is None:
        print("  No model could be selected (all failed to load/benchmark).")
    else:
        meets_acc = chosen.acc >= target_acc
        meets_fps = (chosen.fps or 0) >= target_fps
        print(f"  Recommended model : {chosen.name}")
        print(f"  Reason            : {status}")
        print(f"  Accuracy          : {chosen.acc:.4f}  "
              f"(target {target_acc}  → {'OK' if meets_acc else 'BELOW'})")
        print(f"  Measured FPS      : {(chosen.fps or 0):.2f}  "
              f"(target {target_fps} → {'OK' if meets_fps else 'BELOW'})")
        if scores and chosen.name in scores:
            print(f"  MSPE score        : {scores[chosen.name]:.4f}")

    # table of everything that was actually benchmarked
    benched = [s for s in specs if s.fps is not None or s.error]
    if benched:
        print("\n  Models evaluated this run:")
        print(f"  {'Model':<18}{'Acc':>8}{'FPS':>10}{'MSPE':>8}  Note")
        print("  " + "-" * 60)
        for s in sorted(specs, key=lambda x: x.acc):
            if s.fps is None and not s.error:
                continue
            fps = f"{s.fps:.2f}" if s.fps else "—"
            ms = f"{scores[s.name]:.3f}" if scores and s.name in scores else "—"
            note = s.error or ("← chosen" if chosen and s.name == chosen.name else "")
            print(f"  {s.name:<18}{s.acc:>8.3f}{fps:>10}{ms:>8}  {note}")
    n_run = sum(1 for s in specs if s.fps is not None)
    print(f"\n  Models actually run: {n_run} / {len(specs)} "
          f"(binary search avoids running them all).")
    print("=" * 70)

    if out_csv:
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "accuracy", "measured_fps", "mspe",
                        "meets_acc", "meets_fps", "error", "chosen"])
            for s in sorted(specs, key=lambda x: x.acc):
                w.writerow([
                    s.name, s.acc, f"{s.fps:.3f}" if s.fps else "",
                    f"{scores[s.name]:.4f}" if scores and s.name in scores else "",
                    s.acc >= target_acc,
                    (s.fps or 0) >= target_fps if s.fps else "",
                    s.error or "",
                    "yes" if chosen and s.name == chosen.name else "",
                ])
        print(f"  Detailed results written to: {out_csv}")
