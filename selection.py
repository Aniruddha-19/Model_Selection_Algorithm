"""
selection.py
============
The modified binary search over models sorted ascending by accuracy, plus the
MSPE score (accuracy+FPS combo) computed for EVERY model on EVERY run.

ALGORITHM
---------
1.  Sort the models ASCENDING by accuracy.
2.  Build the "candidate array" by EXCLUDING low-accuracy models (acc < target).
    Every candidate already meets the accuracy goal.
3.  Modified binary search on the candidate array:
        - start at the MIDDLE candidate, run it, measure FPS.
        - if FPS goal met  -> record best-so-far and search the UPPER half for
          an even higher-accuracy model that still meets the FPS goal.
        - if FPS goal NOT met -> heavier models are only slower, so EXCLUDE this
          model and everything above it; binary search the LOWER half.
4.  The best-so-far is the HIGHEST-accuracy model that also meets the FPS goal.
5.  Regardless of whether step 4 found anything, benchmark every remaining
    model and compute the MSPE (mean squared percentage error vs both
    targets) for ALL of them. If no model met both goals, the chosen model is
    whichever has the MIN MSPE (closest to both targets).

This runs only ~log2(N) extra models through the binary search before falling
back to running everything; use --run-all to skip the binary search entirely.
"""

from benchmark import measure_fps
from scoring import compute_mspe


def select_model(specs, images, target_acc, target_fps, device, warmup):
    """Return (chosen_spec, status_str, mspe_scores)."""
    ordered = sorted(specs, key=lambda s: s.acc)            # ascending accuracy

    # Step 2 — exclude low-accuracy models
    candidates = [s for s in ordered if s.acc >= target_acc]
    print(f"\nSorted by accuracy: {[s.name for s in ordered]}")
    print(f"Candidates meeting acc≥{target_acc}: "
          f"{[s.name for s in candidates] or '(none)'}\n")

    # Step 3 — binary search for the highest-accuracy candidate fast enough
    best = None
    lo, hi = 0, len(candidates) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        spec = candidates[mid]
        fps = measure_fps(spec, images, device, warmup)
        meets_fps = (fps >= target_fps) and (spec.error is None)
        print(f"    binary-search mid={mid} [{spec.name}] "
              f"acc={spec.acc} fps={fps:.2f} "
              f"→ {'FPS OK' if meets_fps else 'too slow'}")
        if meets_fps:
            best = spec          # meets acc (filtered) + fps; aim higher
            lo = mid + 1
        else:
            hi = mid - 1         # heavier models only slower → search lower

    # Step 5 — always benchmark every model and score it, win or lose
    print("\n[scoring] benchmarking every remaining model and computing MSPE "
          "for all of them.")
    for s in ordered:
        measure_fps(s, images, device, warmup)
    scores = compute_mspe(ordered, target_acc, target_fps)

    if best is not None:
        return best, "meets BOTH accuracy and FPS goals (highest such accuracy)", scores

    reason = "no model meets the accuracy goal" if not candidates \
        else "no candidate met the FPS goal"
    if not scores:
        return None, f"{reason}; and no model could be benchmarked", scores
    best_name = min(scores, key=scores.get)
    best = next(s for s in ordered if s.name == best_name)
    return best, f"best accuracy/FPS compromise (MSPE) — {reason}", scores
