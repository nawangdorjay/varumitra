"""Router tests on a synthetic mini-district + the cleaning tests."""

import networkx as nx
import pandas as pd

from varumitra.data.clean_and_format import clean_hydro_series
from varumitra.routing.shelter_router import ShelterRouter


def _mini_router(tmp_path):
    # 4 nodes in a line + one branch: 0-1-2-3 and 1-4
    nodes = pd.DataFrame({"node_id": [0, 1, 2, 3, 4],
                           "lat": [27.40, 27.41, 27.42, 27.43, 27.405],
                           "lon": [94.40, 94.41, 94.42, 94.43, 94.415]})
    edges = pd.DataFrame({
        "way_id": [1, 1, 1, 2], "u": [0, 1, 2, 1], "v": [1, 2, 3, 4],
        "length_m": [1100, 1100, 1100, 700], "highway": ["primary"] * 4,
        "speed_kph": [50] * 4, "travel_time_s": [79.2, 79.2, 79.2, 50.4]})
    nodes.to_csv(tmp_path / "nodes.csv", index=False)
    edges.to_csv(tmp_path / "edges.csv", index=False)

    class S:  # tiny shelter dataclass stand-in
        def __init__(self, id, lat, lon, capacity):
            self.id, self.lat, self.lon, self.capacity = id, lat, lon, capacity
    shelters = [S("S01", 27.43, 94.43, 100)]
    return ShelterRouter(tmp_path / "edges.csv", tmp_path / "nodes.csv", shelters)


def test_routing_basic(tmp_path):
    router = _mini_router(tmp_path)
    results = router.plan([{"id": "R1", "node": 0, "people": 5}])
    assert results[0].status == "routed"
    assert results[0].shelter_id == "S01"
    assert results[0].travel_time_s > 0


def test_flooded_edge_blocks_path(tmp_path):
    router = _mini_router(tmp_path)
    # flood the final edge (2-3) -> shelter unreachable
    router.set_flood_cells([(94.425, 27.425, 94.435, 27.435)])
    results = router.plan([{"id": "R1", "node": 0, "people": 5}])
    assert results[0].status == "unreachable"


def test_capacity_exhaustion(tmp_path):
    router = _mini_router(tmp_path)
    reqs = [{"id": f"R{i}", "node": 0, "people": 60} for i in range(3)]
    results = router.plan(reqs)
    routed = [r for r in results if r.status == "routed"]
    unreachable = [r for r in results if r.status == "unreachable"]
    assert len(routed) == 1 and len(unreachable) == 2   # capacity 100


def test_clean_hydro_series(tmp_path):
    df = pd.DataFrame({
        "date": ["2022-01-01", "2022-01-02", "2022-01-02", "2022-01-05",
                 "2022-01-06", "2022-01-10"],
        "rainfall_mm": [0.0, 5.0, 5.0, 800.0, 2.0, 0.0],   # duplicate + out-of-bounds
    })
    clean, stats = clean_hydro_series(df, "rainfall_mm", (0.0, 600.0))
    assert stats["duplicate_dates_dropped"] == 1
    assert stats["out_of_bounds"] == 1          # 800 mm removed
    assert clean.loc["2022-01-05", "qc_flag"] == "interpolated"   # refilled, flagged
    assert clean.loc["2022-01-05", "rainfall_mm"] < 600.0
    assert set(clean["qc_flag"].unique()) <= {"ok", "gap", "interpolated"}


def test_metrics_module():
    import numpy as np
    from varumitra.models.metrics import csi_pod_far, iou, regression
    y = np.array([1, 1, 1, 0, 0])
    p = np.array([1, 1, 0, 0, 0])
    assert abs(iou(y, p) - 2 / 3) < 1e-9
    scores = csi_pod_far(y, p)
    assert scores["hits"] == 2 and scores["misses"] == 1
    assert scores["pod"] == 2 / 3 and scores["far"] == 0.0
    reg = regression(np.array([1.0, 2.0]), np.array([2.0, 2.0]))
    assert abs(reg["mae"] - 0.5) < 1e-9 and reg["bias"] == 0.5
