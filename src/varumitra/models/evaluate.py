"""End-to-end evaluation summary across all VaruMitra capabilities.

Gathers the real run metrics (segmentation, forecast), runs the routing
performance test on the real OSM graph, exercises a live voice dialog
and writes results/summary.json - the single file the demo and the
documentation quote.
"""

from __future__ import annotations

import json

from ..config import load_config as _load_config
from ..routing.shelter_router import ShelterRouter
from ..voice.agent import build_alerts, load_forecast_metrics
from ..voice.dialog import run_damage_call


def main(argv: list | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="varumitra-evaluate")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    cfg = _load_config(args.config)

    seg = json.loads((cfg.paths.results / "segmentation_metrics.json").read_text())
    fc = json.loads((cfg.paths.results / "forecast_metrics.json").read_text())

    router = ShelterRouter(cfg.paths.clean / "osm" / "edges.csv",
                           cfg.paths.clean / "osm" / "nodes.csv",
                           cfg.routing.shelters)
    routing_perf = router.perf_test(n_requests=200)

    dialog, utterances = run_damage_call(lang="hi", village="Sissibargaon")

    summary = {
        "district": cfg.district.label,
        "segmentation": {
            "iou_water_bearing": seg["iou_test_water_bearing_patches"],
            "mndwi_baseline_water_bearing": seg["mndwi_baseline_iou_water_bearing"],
            "iou_pooled_micro": seg["iou_test_pooled_micro"],
            "patches": sum(seg["train/val/test_patches"]),
        },
        "forecast_72h": {
            "mae_m3s": fc["mae_72h_m3s"], "csi": fc["csi_72h"],
            "pod": fc["pod_72h"], "far": fc["far_72h"],
            "threshold_m3s": fc["flood_threshold_m3s"],
        },
        "routing": routing_perf,
        "voice": {"languages": list(cfg.voice.languages),
                  "damage_report_complete": dialog.report.complete,
                  "sample_confirm": utterances[-1]},
    }
    dest = cfg.paths.results / "summary.json"
    dest.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
