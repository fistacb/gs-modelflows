"""Dimensionless design tolerances. Explicit inspection policy and physical contact."""
import json
from pathlib import Path
import numpy as np

DEFAULTS = json.loads(Path(__file__).with_name("fit_defaults.json").read_text())


def tolerances(cfg, ref=None):
    ref = ref or {}
    base = DEFAULTS["quality"]
    limits = {**base, **cfg.get("quality", {}), **ref.get("quality", {})}
    if "min_iou" in ref:
        limits["min_iou"] = ref["min_iou"]
    if set(limits)!=set(base) or any(not 0<=x<=1 for x in limits.values()):
        raise ValueError("Invalid quality tolerance")
    if any(limits[k]==0 for k in ("size","offset","section","hem","gain","max_step")):
        raise ValueError("Positive error scales and correction steps required")
    return limits


def ratios(r, limits):
    values = []
    for key,actual in (("size",r["size_error"]),("offset",r["offset"]),
                       ("outside",r["outside"]),("min_iou",1-r["iou"])):
        allowed = 1-limits[key] if key=="min_iou" else limits[key]
        # Exact constraints: keep scores finite for JSON and rank by violation.
        values.append(actual/allowed if allowed else (1+actual if actual else 0))
    return values


def contact_shift(gaps, rule, mode):
    # A gap is the outward displacement required by a corresponding sample.
    # Explicit compliance is in the same units as gaps. Zero means no penetration.
    if "penetration_fraction" in rule:
        raise ValueError("Use measured compression instead of a penetration percentile")
    allowance = float(rule.get("compression",0))
    if not np.isfinite(allowance) or allowance<0:
        raise ValueError("Invalid contact compression")
    return float(np.max(gaps)-allowance)
