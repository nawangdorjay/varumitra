"""
build_demo_data.py — bake the REAL cleaned data + model outputs into a single
payload file that the offline dashboard (dashboard/index.html) renders.

WHY A BUILD STEP?
-----------------
The demo must run offline on any laptop (and inside the demo video), so we do
NOT fetch at render time: this script snapshots the cleaned tables, the OSM
geometry and the model runs into dashboard/assets/data.js. Every number on
screen is traceable to:
    data/clean/*.parquet  →  runs/*.json  →  results/*.json
Nothing on the dashboard is hand-typed.

Optional inputs (the dashboard degrades gracefully when one is missing):
    data/raw/osm/*/dhemaji_roads_geom.json   Overpass `out geom` road geometry
    data/raw/osm/water/dhemaji_water.json    Overpass `out geom` rivers + water
    runs/forecast_lstm.pt                    trained FloodLSTM checkpoint

USAGE
-----
    python -m src.dashboard.build_demo_data
    → writes dashboard/assets/data.js   (window.DASH = {...})
"""

from __future__ import annotations

import heapq
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CLEAN = REPO / "data" / "clean"
RUNS = REPO / "runs"
RESULTS = REPO / "results"
RAW = REPO / "data" / "raw"
OUT = REPO / "dashboard" / "assets" / "data.js"

REPLAY_STATION = "Jiadhal_Dhemaji"
REPLAY_START, REPLAY_END = "2022-06-01", "2022-10-31"
WALK_KMPH = 5.0                      # same assumption as src/routing/shelter_router.py
RIVERSIDE_KM = 1.0                   # exposure proxy: village within 1 km of mapped water

# Map window (Dhemaji district) → 1000-unit-wide plane, equirectangular.
MAP = dict(lat0=27.17, lon0=94.30, lat1=27.88, lon1=95.19, width=1000.0)
K = math.cos(math.radians(27.5))
_SX = MAP["width"] / ((MAP["lon1"] - MAP["lon0"]) * K)
MAJOR = ("trunk", "primary", "secondary")


def proj(lon: float, lat: float) -> list[float]:
    return [round((lon - MAP["lon0"]) * K * _SX, 1),
            round((MAP["lat1"] - lat) * _SX, 1)]


def rdp(pts: list, eps: float) -> list:
    """Iterative Ramer–Douglas–Peucker on projected points."""
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        (x0, y0), (x1, y1) = pts[a], pts[b]
        dx, dy = x1 - x0, y1 - y0
        norm = math.hypot(dx, dy) or 1e-9
        dmax, idx = -1.0, -1
        for i in range(a + 1, b):
            x, y = pts[i]
            d = abs(dy * (x - x0) - dx * (y - y0)) / norm
            if d > dmax:
                dmax, idx = d, i
        if dmax > eps:
            keep[idx] = True
            stack += [(a, idx), (idx, b)]
    return [p for p, k in zip(pts, keep) if k]


def hav(a: tuple, b: tuple) -> float:
    """Great-circle distance in metres (same formula as the project router)."""
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = math.radians(b[0] - a[0]), math.radians(b[1] - a[1])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371000.0 * math.asin(math.sqrt(h))


def _in_window(pts, margin=0.02) -> bool:
    lats = [p[0] for p in pts]
    lons = [p[1] for p in pts]
    return (max(lats) > MAP["lat0"] - margin and min(lats) < MAP["lat1"] + margin
            and max(lons) > MAP["lon0"] - margin and min(lons) < MAP["lon1"] + margin)


def stitch(segs: list) -> list:
    """Join relation members into closed rings by matching end points."""
    segs = [list(s) for s in segs if len(s) >= 2]
    rings = []
    while segs:
        ring = segs.pop()
        while ring[0] != ring[-1] and segs:
            end = ring[-1]
            j = next((i for i, s in enumerate(segs) if s[0] == end or s[-1] == end), None)
            if j is None:
                break
            s = segs.pop(j)
            ring += s[1:] if s[0] == end else s[-2::-1]
        if ring[0] == ring[-1] and len(ring) >= 4:
            rings.append(ring)
    return rings


# --------------------------------------------------------------------------- #
# 1 · map geometry (OpenStreetMap, © OSM contributors, ODbL)
# --------------------------------------------------------------------------- #
def build_map(villages: list, shelters: list) -> dict:
    out = {"height": round((MAP["lat1"] - MAP["lat0"]) * _SX, 1),
           "bbox": [MAP["lon0"], MAP["lat0"], MAP["lon1"], MAP["lat1"]],
           "roads": {}, "water": [], "water_inner": [], "rivers": [], "labels": [],
           "villages": [], "shelters": [], "routes": [], "routing": None,
           "riverside_villages": None}

    roads_raw = []
    road_files = sorted(RAW.glob("osm/*/dhemaji_roads_geom.json"))
    if road_files:
        for e in json.loads(road_files[-1].read_text(encoding="utf-8"))["elements"]:
            hw = e.get("tags", {}).get("highway", "")
            pts = [(g["lat"], g["lon"]) for g in e.get("geometry", [])]
            if len(pts) >= 2 and _in_window(pts):
                roads_raw.append((hw, pts))
    groups = {"major": [], "minor": [], "track": []}
    for hw, pts in roads_raw:
        groups["major" if hw in MAJOR else "track" if hw == "track" else "minor"].append(pts)
    eps = {"major": 0.3, "minor": 0.6, "track": 1.0}
    for g, ways in groups.items():
        if g == "track":                       # keep only the longer tracks — detail for detail's sake
            ways = [w for w in ways if len(w) >= 4]
        out["roads"][g] = {"n": len(ways), "d": " ".join(
            "M" + "L".join(f"{x},{y}" for x, y in rdp([proj(lon, lat) for lat, lon in w], eps[g]))
            for w in ways)}
    out["roads"]["ways"] = len(roads_raw)

    water_file = RAW / "osm" / "water" / "dhemaji_water.json"
    fills, inners, lines = [], [], []
    if water_file.exists():
        for e in json.loads(water_file.read_text(encoding="utf-8"))["elements"]:
            tags = e.get("tags", {})
            if e["type"] == "way":
                pts = [(g["lat"], g["lon"]) for g in e.get("geometry", [])]
                if len(pts) < 2 or not _in_window(pts):
                    continue
                if tags.get("natural") == "water" or tags.get("waterway") == "riverbank":
                    if pts[0] == pts[-1]:
                        fills.append(pts)
                elif tags.get("waterway"):
                    lines.append((tags["waterway"], pts, tags.get("name", "")))
            elif e["type"] == "relation":
                for m in e.get("members", []):
                    pts = [(g["lat"], g["lon"]) for g in m.get("geometry", [])]
                    if len(pts) >= 2:
                        (inners if m.get("role") == "inner" else fills).append(pts)
        fills, inners = stitch(fills), stitch(inners)
    out["water"] = [[list(p) for p in rdp([proj(lon, lat) for lat, lon in r], 0.35)]
                    for r in fills]
    out["water_inner"] = [[list(p) for p in rdp([proj(lon, lat) for lat, lon in r], 0.35)]
                          for r in inners]
    for kind, pts, name in lines:
        simp = rdp([proj(lon, lat) for lat, lon in pts], 0.3)
        if len(simp) < 2:
            continue
        length = sum(math.dist(a, b) for a, b in zip(simp, simp[1:]))
        out["rivers"].append({"kind": kind, "len": round(length, 1),
                              "d": "M" + "L".join(f"{x},{y}" for x, y in simp)})
        if name and length > 45:
            mid = simp[len(simp) // 2]
            out["labels"].append({"name": name, "x": mid[0], "y": mid[1],
                                  "len": round(length, 1)})
    out["labels"] = sorted(out["labels"], key=lambda l: -l["len"])[:7]
    out["rivers"].sort(key=lambda r: -r["len"])

    for v in villages:
        out["villages"].append(dict(v, xy=proj(v["lon"], v["lat"])))
    for s in shelters:
        out["shelters"].append(dict(s, xy=proj(s["lon"], s["lat"])))

    # exposure proxy: villages within RIVERSIDE_KM of mapped water (any vertex)
    water_pts = [(lat, lon) for r in fills + inners for lat, lon in r] + \
                [(lat, lon) for _, pts, _ in lines for lat, lon in pts]
    if water_pts:
        wl = np.array(water_pts)
        near = 0
        for v in out["villages"]:
            d_km = float(np.sqrt(((wl[:, 0] - v["lat"]) * 111.0) ** 2 +
                                 ((wl[:, 1] - v["lon"]) * 111.0 * K) ** 2).min())
            v["dist_water_km"] = round(d_km, 2)
            near += d_km <= RIVERSIDE_KM
        out["riverside_villages"] = near
        out["riverside_rule"] = f"within {RIVERSIDE_KM:g} km of a mapped river or water body"

    # real evacuation paths over the fetched road network
    if roads_raw:
        out["routes"], out["routing"] = route_all(roads_raw, out["villages"], out["shelters"])
    return out


def route_all(roads_raw: list, villages: list, shelters: list) -> tuple:
    index, coords, adj = {}, [], []
    for _, pts in roads_raw:
        prev = None
        for lat, lon in pts:
            key = (round(lat, 6), round(lon, 6))
            u = index.get(key)
            if u is None:
                u = len(coords)
                index[key] = u
                coords.append((lat, lon))
                adj.append([])
            if prev is not None and u != prev:
                d = hav(coords[prev], coords[u])
                adj[prev].append((u, d))
                adj[u].append((prev, d))
            prev = u
    la, lo = np.array([c[0] for c in coords]), np.array([c[1] for c in coords])

    def nearest(lat, lon):
        return int(np.argmin((la - lat) ** 2 + ((lo - lon) * K) ** 2))

    def path_from(src, targets, cutoff=40000.0):
        targets, dist, prev = set(targets), {src: 0.0}, {}
        pq = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, math.inf):
                continue
            if u in targets:
                path = [u]
                while u in prev:
                    u = prev[u]
                    path.append(u)
                return d, path[::-1]
            if d > cutoff:
                continue
            for v, w in adj[u]:
                nd = d + w
                if nd < dist.get(v, math.inf):
                    dist[v], prev[v] = nd, u
                    heapq.heappush(pq, (nd, v))
        return None, None

    shelter_nodes = {}
    for s in shelters:
        shelter_nodes.setdefault(nearest(s["lat"], s["lon"]), s["name"])
    routes, t0 = [], time.perf_counter()
    for v in villages:
        d_m, path = path_from(nearest(v["lat"], v["lon"]), shelter_nodes)
        if path is None:
            routes.append({"village": v["name"], "status": "NO_SHELTER within 40 km", "d": ""})
            continue
        end = path[-1]
        xy = [v["xy"]] + [proj(coords[u][1], coords[u][0]) for u in path]
        routes.append({"village": v["name"], "shelter": shelter_nodes[end],
                       "km": round(d_m / 1000, 1),
                       "walk_min": round(d_m / 1000 / WALK_KMPH * 60),
                       "n": len(path), "d": "M" + "L".join(f"{x},{y}" for x, y in xy)})
    elapsed = time.perf_counter() - t0
    routed = sum(1 for r in routes if r.get("shelter"))
    return routes, {
        "nodes": len(coords), "edges": sum(len(a) for a in adj) // 2,
        "villages": len(villages), "routed": routed, "elapsed_s": round(elapsed, 3),
        "mean_walk_min": round(np.mean([r["walk_min"] for r in routes if r.get("walk_min")]), 1),
        "rule": f"shortest path on the OpenStreetMap road network, walking {WALK_KMPH:g} km/h, "
                "no flood mask for this build"}


# --------------------------------------------------------------------------- #
# 2 · everything else
# --------------------------------------------------------------------------- #
def build_forecast(series: pd.DataFrame, danger: float, replay_dates: list) -> dict:
    fm = json.loads((RUNS / "forecast_metrics.json").read_text(encoding="utf-8"))
    rows = fm["stations"]
    res = json.loads((RESULTS / "forecast_metrics.json").read_text(encoding="utf-8"))
    h = res["horizons"]
    sdf = series[series.station == REPLAY_STATION].sort_values("date").tail(30)
    out = {
        "run": {"model": fm["model"], "protocol": fm["protocol"],
                "train_windows": fm["train_windows"], "test_windows": fm["test_windows"],
                "trained_at": fm.get("trained_at", "")},
        "stations": [{k: s[k] for k in ("station", "danger_level_m3s", "peak_MAE_m3s",
                                        "persistence_peak_MAE_m3s", "CSI", "FAR")}
                     for s in rows],
        "csi_mean": round(float(np.mean([s["CSI"] for s in rows])), 3),
        "horizons": [{"h": k[1:-1], "mae": v["mae_m3s"], "csi": v["csi"],
                      "pod": v["pod"], "far": v["far"]} for k, v in h.items()],
        "horizons_note": f"{res['model']} · {res['data']} · {res['epochs']} epochs",
        "station": REPLAY_STATION, "danger": round(danger, 1),
        "history": {"dates": [str(x.date())[5:] for x in sdf["date"]],
                    "discharge": [round(float(v), 1) for v in sdf["discharge_m3s"]]},
        "issues": None,
    }
    ckpt = RUNS / "forecast_lstm.pt"
    if ckpt.exists():
        # Issue a real 72 h forecast for every replay day: the model sees the 30
        # days ending on that day, exactly as it was trained (per-station stats
        # from the train years only — NOT the 30-day window's own statistics).
        import torch
        from src.models.lstm_forecast import (FloodLSTM, LOOKBACK_DAYS,
                                              danger_crossing_probability, make_features)
        full = series[series.station == REPLAY_STATION].sort_values("date").reset_index(drop=True)
        feats = make_features(full)                       # (n, 4) — needs full history for lags
        dis = full["discharge_m3s"].to_numpy(dtype=float)
        train = (full.date.dt.year <= 2023).to_numpy()    # same normalisation as training
        rm, rs = np.nanmean(feats[train, 0]) or 0.0, np.nanstd(feats[train, 0]) or 1.0
        dm, ds = np.nanmean(dis[train]) or 0.0, np.nanstd(dis[train]) or 1.0
        feats[:, 0] = (feats[:, 0] - rm) / rs
        feats[:, 1] = (feats[:, 1] - dm) / ds
        feats = np.array(pd.DataFrame(feats).ffill().bfill().to_numpy(), dtype=np.float32)
        model = FloodLSTM()
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.eval()
        pos = {d.date(): i for i, d in enumerate(full["date"])}
        n = len(full)

        def issue(day) -> dict | None:
            i = pos.get(day)
            if i is None or i + 1 < LOOKBACK_DAYS:
                return None
            with torch.no_grad():
                y = model(torch.from_numpy(feats[i + 1 - LOOKBACK_DAYS:i + 1][None])).numpy().ravel()
            traj = y * ds + dm
            actual = (np.interp(np.arange(0, 72, 6.0), np.arange(3) * 24.0, dis[i + 1:i + 4])
                      if i + 3 < n else None)
            return {"traj": [round(float(v), 1) for v in traj],
                    "actual": None if actual is None else [round(float(v), 1) for v in actual],
                    "p_danger": round(float(danger_crossing_probability(traj, danger)), 3)}

        out["issues"] = [issue(pd.Timestamp(d).date()) for d in replay_dates]
        out["latest"] = issue(full["date"].iloc[-1].date())
        out["latest_date"] = str(full["date"].iloc[-1].date())
        out["note"] = ("2022 lies inside the training period — the replay shows model behaviour; "
                       "held-out skill (2025-26) is in the station table")
    return out


def build_voice(fm_metrics: dict) -> dict:
    from src.varumitra.voice.dialog import run_damage_call
    from src.varumitra.voice.languages import REVIEW_STATUS, render
    from src.voice.voice_agent import process_voice_note

    pod = float(fm_metrics["horizons"]["h72h"]["pod"])
    level = "rising" if pod >= 0.4 else "stable"
    alerts = {}
    for lang, village in (("hi", "Sissibargaon"), ("as", "Dhemaji"), ("bho", "Gogamukh")):
        alerts[lang] = {
            "village": village,
            "text": render(lang, "alert", village=village, hours=72, level=level),
            "en": render("en", "alert", village=village, hours=72, level=level),
            "reviewed": bool(REVIEW_STATUS[lang]),
            "pod": round(pod, 2)}
    tickets = []
    for name in ("note_bhojpuri_01.wav", "note_hindi_01.wav", "note_assamese_01.wav"):
        tk = process_voice_note(name)
        tickets.append({"file": name, "transcript": tk.transcript, "language": tk.language,
                        "intents": [i[0] for i in tk.intents], "village": tk.village,
                        "needs_human_verify": tk.needs_human_verify, "ticket": tk.ticket})
    dialog, utterances = run_damage_call("hi", "Sissibargaon")
    return {"alerts": alerts, "tickets": tickets, "pod": round(pod, 2),
            "dialog": {"village": dialog.report.village, "damage_type": dialog.report.damage_type,
                       "extent": dialog.report.extent, "turns": len(utterances),
                       "confirm": utterances[-1]}}


def main() -> None:
    sources = []
    series = pd.read_parquet(CLEAN / "series_station_day.parquet")
    sources.append("data/clean/series_station_day.parquet")
    census = pd.read_parquet(CLEAN / "district_census.parquet")
    d = census[census.district == "Dhemaji"].iloc[0]
    shelters_fc = json.loads((CLEAN / "shelters.geojson").read_text(encoding="utf-8"))
    villages_fc = json.loads((CLEAN / "villages.geojson").read_text(encoding="utf-8"))
    shelters = [f["properties"] | {"lat": f["geometry"]["coordinates"][1],
                                   "lon": f["geometry"]["coordinates"][0]}
                for f in shelters_fc["features"]]
    villages = [f["properties"] | {"lat": f["geometry"]["coordinates"][1],
                                   "lon": f["geometry"]["coordinates"][0]}
                for f in villages_fc["features"]]
    qc = pd.read_csv(CLEAN / "qc_report.csv")
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    seg = json.loads((RESULTS / "segmentation_metrics.json").read_text(encoding="utf-8"))
    sources += ["data/clean/district_census.parquet", "data/clean/villages.geojson",
                "data/clean/shelters.geojson", "data/clean/qc_report.csv",
                "results/summary.json", "results/segmentation_metrics.json"]

    station = series[series.station == REPLAY_STATION].sort_values("date")
    window = station[(station.date >= REPLAY_START) & (station.date <= REPLAY_END)]
    danger = float(np.nanpercentile(station["discharge_m3s"], 90))

    payload: dict = {
        "generated": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "district": {
            "name": "Dhemaji, Assam", "population": int(d.population),
            "households": int(d["Households"]),
            "rural_households": int(d["Rural_Households"]),
            "agricultural_workers": int(d["Agricultural_Workers"]),
            "river_water_households": int(d["Main_source_of_drinking_water_River_Canal_Households"]),
            "source": "Census 2011 Primary Census Abstract (cleaned)"},
        "series": {"rows": int(len(series)), "stations": int(series.station.nunique()),
                   "date_min": str(series.date.min().date()), "date_max": str(series.date.max().date()),
                   "station_names": sorted(series.station.unique().tolist())},
        "replay": {
            "station": REPLAY_STATION, "danger": round(danger, 1),
            "dates": [str(x.date()) for x in window["date"]],
            "discharge": [round(float(v), 1) for v in window["discharge_m3s"]],
            "rain": [round(float(v), 1) for v in window["rain_mm"]],
            "peak": round(float(window["discharge_m3s"].max()), 1),
            "peak_date": str(window.loc[window["discharge_m3s"].idxmax(), "date"].date()),
            "above_days": int((window["discharge_m3s"] > danger).sum())},
        "routing_benchmark": summary["routing"],
        "seg": {
            "model": seg["model"], "data": seg["data"], "epochs": seg["epochs"],
            "split": seg["train/val/test_patches"],
            "iou_water_bearing": seg["iou_test_water_bearing_patches"],
            "mndwi_water_bearing": seg["mndwi_baseline_iou_water_bearing"],
            "iou_per_patch_mean": seg["iou_test_per_patch_mean"],
            "iou_pooled_micro": seg["iou_test_pooled_micro"],
            "per_patch": seg["per_patch"],
            "iou_summary": summary["segmentation"]["iou_water_bearing"]},
        "qc": qc.to_dict("records"),
        "roads_count": json.loads((CLEAN / "roads_count.json").read_text(encoding="utf-8")),
    }
    payload["map"] = build_map(villages, shelters)
    payload["forecast"] = build_forecast(series, danger, list(window["date"]))
    payload["voice"] = build_voice(json.loads((RESULTS / "forecast_metrics.json").read_text(encoding="utf-8")))
    sources += ["runs/forecast_metrics.json", "runs/forecast_lstm.pt",
                "results/forecast_metrics.json"]
    payload["sources"] = sources

    OUT.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    OUT.write_text("// Generated by src/dashboard/build_demo_data.py — do not edit by hand\n"
                   "const DASH = " + body + ";\nwindow.DASH = DASH;\n", encoding="utf-8")
    m, fc = payload["map"], payload["forecast"]
    print(f"demo payload → {OUT} ({OUT.stat().st_size:,} bytes)")
    print(f"roads ways {m['roads']['ways']} · water polys {len(m['water'])} · rivers {len(m['rivers'])}")
    print(f"routes {len(m['routes'])} · routing {m['routing']}")
    iss = [i for i in (fc["issues"] or []) if i]
    print(f"forecast issues {len(iss)} · max P(danger) {max((i['p_danger'] for i in iss), default=None)} "
          f"· latest {fc.get('latest') and fc['latest']['traj'][:3]}")
    print(f"replay above danger on {payload['replay']['above_days']} days · peak {payload['replay']['peak']} "
          f"on {payload['replay']['peak_date']} · danger {payload['replay']['danger']}")


if __name__ == "__main__":
    main()
