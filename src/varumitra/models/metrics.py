"""Segmentation + hydrology metrics.

Flood-relevant verification scores (the SIC target table):
  IoU / Dice for water segmentation; CSI (critical success index),
  POD (probability of detection) and FAR (false-alarm ratio) for
  threshold-exceedance flood warnings.
"""

from __future__ import annotations

import numpy as np


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else float("nan")


def iou(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Jaccard/IoU for the positive (water) class, optional validity mask."""
    if mask is not None:
        keep = mask.astype(bool)
        y_true, y_pred = y_true[keep], y_pred[keep]
    y_true, y_pred = y_true.astype(bool), y_pred.astype(bool)
    inter = np.logical_and(y_true, y_pred).sum()
    union = np.logical_or(y_true, y_pred).sum()
    return _safe_div(inter, union)


def dice(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = y_true.astype(bool), y_pred.astype(bool)
    inter = np.logical_and(y_true, y_pred).sum()
    return _safe_div(2 * inter, y_true.sum() + y_pred.sum())


def csi_pod_far(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Binary contingency scores for threshold-exceedance events.

    CSI = hits / (hits + misses + false alarms) - the standard flood
    forecast verification score; POD and FAR decompose it.
    """
    y_true, y_pred = y_true.astype(bool), y_pred.astype(bool)
    hits = np.logical_and(y_true, y_pred).sum()
    misses = np.logical_and(y_true, ~y_pred).sum()
    false_alarms = np.logical_and(~y_true, y_pred).sum()
    correct_neg = np.logical_and(~y_true, ~y_pred).sum()
    return {
        "csi": _safe_div(hits, hits + misses + false_alarms),
        "pod": _safe_div(hits, hits + misses),
        "far": _safe_div(false_alarms, hits + false_alarms),
        "hits": int(hits), "misses": int(misses),
        "false_alarms": int(false_alarms), "correct_negatives": int(correct_neg),
    }


def regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = np.asarray(y_pred) - np.asarray(y_true)
    return {
        "mae": float(np.nanmean(np.abs(err))),
        "rmse": float(np.sqrt(np.nanmean(err ** 2))),
        "bias": float(np.nanmean(err)),
        "n": int(len(err)),
    }
