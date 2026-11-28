"""vm.exposure — who and what is in the water.

Consumes the district water mask from segmentation + the village registry
and produces per-village and per-block impact: population exposed, cattle
exposed, fraction flooded, and the recommended shelter assignment input.
This is the bridge between perception (pixels) and response (people).
"""

from __future__ import annotations

import numpy as np


def village_exposure(water_mask: np.ndarray, villages: list[dict],
                     radius: int = 2) -> list[dict]:
    """Flooded village = its pixel (or immediate radius, tolerant to mask
    jitter) is water. Population/cattle exposure scaled by flooded fraction
    of the village's 5x5 neighbourhood — coarse by design, honest in docs.
    """
    h, w = water_mask.shape
    out = []
    pad = radius
    for v in villages:
        x, y = v["x"], v["y"]
        x0, x1 = max(0, x - pad), min(w, x + pad + 1)
        y0, y1 = max(0, y - pad), min(h, y + pad + 1)
        patch = water_mask[y0:y1, x0:x1]
        frac = float(patch.mean())
        flooded = frac > 0.30
        out.append({
            "id": v["id"], "name": v["name"], "block": v["block"],
            "x": x, "y": y, "pop": v["pop"], "cattle": v["cattle"],
            "flooded_frac": round(frac, 3),
            "flooded": bool(flooded),
            "pop_exposed": int(round(v["pop"] * frac)),
            "cattle_exposed": int(round(v["cattle"] * frac)),
        })
    return out


def block_summary(exposed: list[dict], blocks: list[dict]) -> list[dict]:
    by_block = {b["id"]: {"block": b["id"], "name": b["name"], "pop": 0,
                          "cattle": 0, "villages_flooded": 0, "villages": 0}
                for b in blocks}
    for v in exposed:
        s = by_block[v["block"]]
        s["villages"] += 1
        if v["flooded"]:
            s["villages_flooded"] += 1
            s["pop"] += v["pop_exposed"]
            s["cattle"] += v["cattle_exposed"]
    return sorted(by_block.values(), key=lambda s: -s["pop"])


def total_exposure(exposed: list[dict]) -> dict:
    flooded = [v for v in exposed if v["flooded"]]
    return {
        "villages_flooded": len(flooded),
        "villages_total": len(exposed),
        "pop_exposed": int(sum(v["pop_exposed"] for v in exposed)),
        "cattle_exposed": int(sum(v["cattle_exposed"] for v in exposed)),
    }
