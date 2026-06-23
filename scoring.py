"""
scoring.py
==========
MSPE — Mean Squared Percentage Error of each model from the two targets.
Computed for every model on every run (not just as a fallback), so the
report always shows how close each candidate is to the targets.
"""


def compute_mspe(specs: list, target_acc: float, target_fps: float) -> dict:
    """Mean squared percentage error vs BOTH targets — LOWER is better.

        acc_err = (target_acc - accuracy) / target_acc
        fps_err = (target_fps - fps)      / target_fps
        MSPE    = acc_err**2 + fps_err**2

    0.0 means a model lands exactly on both targets. Error is squared on
    each axis (not capped), so missing a target — in either direction —
    always costs something; the best model is the one with the MIN MSPE.
    """
    valid = [s for s in specs if s.fps and s.fps > 0 and s.acc > 0]
    if not valid:
        return {}
    ta = target_acc if target_acc > 0 else max(s.acc for s in valid)
    tf = target_fps if target_fps > 0 else max(s.fps for s in valid)
    scores = {}
    for s in valid:
        acc_err = (ta - s.acc) / ta
        fps_err = (tf - s.fps) / tf
        scores[s.name] = acc_err ** 2 + fps_err ** 2
    return scores
