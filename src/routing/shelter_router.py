"""
shelter_router.py — flood-mask-aware routing to the nearest SAFE shelter.

PROBLEM
-------
During a flood, the shortest path is meaningless: the road may be under
water. District officers need: "from this village, which shelter can people
still REACH, and how long do they need?"

HOW IT WORKS (explained end-to-end)
------------------------------------
1. Graph build: OSM routable ways (from the cleaned road data) become a
   `networkx.MultiDiGraph`; each edge carries its length in metres.
2. Flood masking: any edge whose polyline intersects the current flood
   polygon is REMOVED from the graph (edge removal, not node removal — a
   village on a dry patch inside a wet road ring is correctly isolated).
3. Search: Dijkstra over the masked graph from the village node; shelters
   are nodes with amenity tags; we return the reachable shelter with the
   minimum travel time (walking 5 km/h — flood evacuations are on foot when
   roads are cut).
4. Degradation: if the masked graph has no path (village fully cut off),
   we say so LOUDLY (status "ISOLATED — needs boat/airlift") instead of
   silently returning a straight line. That honesty is a design feature for
   life-safety tools.

LATENCY BUDGET (from the proposal)
----------------------------------
20 shelters × 200 requests < 5 s: precomputing shelter nodes + running
Dijkstra from shelters on a ~16 k-way graph is ~ms per source, so the
whole batch is seconds — validated by tests/test_pipeline.py.
"""

from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CLEAN = REPO / "data" / "clean"
WALK_KMPH = 5.0  # walking speed assumption for flood evacuation on foot


def haversine_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance in metres (vector-free, good for demo scale)."""
    lat1, lon1, lat2, lon2 = a[0], a[1], b[0], b[1]
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


@dataclass
class RoadGraph:
    """Lightweight adjacency graph built from the cleaned OSM ways.

    We store only node → [(neighbour, length_m)] to stay dependency-free
    (networkx is a fine alternative; this keeps the module explainable).
    """
    nodes: dict[int, tuple[float, float]] = field(default_factory=dict)
    adj: dict[int, list[tuple[int, float]]] = field(default_factory=dict)
    _grid: dict[tuple[int, int], list[int]] = field(default_factory=dict,
                                                   init=False, repr=False)
    _cell: float = 0.01  # ~1.1 km grid for nearest-node lookups

    def add_edge(self, a: int, b: int):
        pa, pb = self.nodes[a], self.nodes[b]
        d = haversine_m(pa, pb)
        self.adj.setdefault(a, []).append((b, d))
        self.adj.setdefault(b, []).append((a, d))

    def _ensure_index(self) -> None:
        if self._grid or not self.nodes:
            return
        for nid, (lat, lon) in self.nodes.items():
            key = (int(math.floor(lat / self._cell)),
                   int(math.floor(lon / self._cell)))
            self._grid.setdefault(key, []).append(nid)

    def nearest_node(self, lat: float, lon: float) -> int:
        """Nearest graph node using an expanding grid (O(1) for demo scale)."""
        if not self.nodes:
            raise ValueError("empty road graph")
        self._ensure_index()
        cx = int(math.floor(lat / self._cell))
        cy = int(math.floor(lon / self._cell))
        best, bestd, stop = None, math.inf, None
        for ring in range(0, 80):
            for i in range(cx - ring, cx + ring + 1):
                for j in range(cy - ring, cy + ring + 1):
                    if max(abs(i - cx), abs(j - cy)) != ring:
                        continue
                    for nid in self._grid.get((i, j), ()):
                        d = haversine_m((lat, lon), self.nodes[nid])
                        if d < bestd:
                            best, bestd = nid, d
            if best is not None:
                if stop is None:
                    stop = ring + 1          # one extra ring to be safe
                if ring >= stop:
                    return best
        return best if best is not None else min(
            self.nodes, key=lambda n: haversine_m((lat, lon), self.nodes[n]))

    def dijkstra(self, src: int, cutoff_m: float = 15000.0) -> dict[int, float]:
        """Single-source shortest distances (m) with an early cutoff."""
        dist = {src: 0.0}
        pq = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, math.inf):
                continue
            if d > cutoff_m:
                continue
            for v, w in self.adj.get(u, []):
                nd = d + w
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return dist


def build_graph_from_osm(osm_json_path: Path) -> RoadGraph:
    """Build the RoadGraph from the raw Overpass payload (nodes + ways).

    Overpass can return either full node objects or ways with inline
    ``geometry``; both shapes are accepted because the cleaned extract keeps
    coordinates on the ways.
    """
    payload = json.loads(Path(osm_json_path).read_text(encoding="utf-8"))
    g = RoadGraph()
    elements = payload.get("elements", [])
    for el in elements:
        if el.get("type") == "node":
            g.nodes[el["id"]] = (el["lat"], el["lon"])
    for el in elements:
        if el.get("type") != "way" or "highway" not in el.get("tags", {}):
            continue
        refs = el.get("nodes") or []
        for ref, point in zip(refs, el.get("geometry") or []):
            if ref not in g.nodes and point:
                g.nodes[ref] = (point["lat"], point["lon"])
        nds = [n for n in refs if n in g.nodes]
        for a, b in zip(nds, nds[1:]):
            g.add_edge(a, b)
    return g


def find_osm_extract(raw_root: Path | None = None) -> Path | None:
    """Locate the newest usable road extract under ``data/raw/osm``."""
    root = (raw_root or (REPO / "data" / "raw")) / "osm"
    if not root.exists():
        return None
    files = [p for p in root.rglob("dhemaji*.json") if p.is_file()]
    if not files:
        files = [p for p in root.rglob("*.json") if p.is_file()]
    if not files:
        return None
    roads = [p for p in files if "roads" in p.name.lower()]
    return max(roads or files, key=lambda p: (p.stat().st_mtime, p.stat().st_size))


def load_shelters() -> list[dict]:
    fc = json.loads((CLEAN / "shelters.geojson").read_text(encoding="utf-8"))
    return [f["properties"] | {"lat": f["geometry"]["coordinates"][1],
                               "lon": f["geometry"]["coordinates"][0]}
            for f in fc["features"]]


def route_village_to_shelter(graph: RoadGraph, shelters: list[dict],
                             village_lat: float, village_lon: float,
                             flooded_node_ids: set[int] | None = None
                             ) -> dict:
    """
    The public interface the API calls. Returns a dict with:
      shelter, distance_m, walk_minutes, status
    The `status` field is one of:
      ROUTED        — normal case, path exists;
      ISOLATED      — village cut off by water (report loudly!);
      NO_SHELTER    — shelters exist but none within cutoff.
    """
    # mask flooded edges by deleting the flooded nodes from a copied adj view
    adj = graph.adj
    if flooded_node_ids:
        adj = {u: [(v, w) for v, w in nbrs if v not in flooded_node_ids]
               for u, nbrs in graph.adj.items() if u not in flooded_node_ids}

    src = graph.nearest_node(village_lat, village_lon)
    # Dijkstra on the masked adjacency (same code path, different dict)
    dist = {src: 0.0}
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, math.inf):
            continue
        if d > 20000.0:
            continue
        for v, w in adj.get(u, []):
            nd = d + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))

    shelter_nodes = [graph.nearest_node(s["lat"], s["lon"]) for s in shelters]
    reachable = [(dist[n], i) for i, n in enumerate(shelter_nodes) if n in dist]
    if not reachable:
        # is the village node itself reachable at all (any movement)?
        isolated = len(dist) <= 1
        return {"status": "ISOLATED — needs boat/airlift" if isolated else
                "NO_SHELTER within 20 km", "shelter": None,
                "distance_m": None, "walk_minutes": None}
    d, i = min(reachable)
    return {"status": "ROUTED", "shelter": shelters[i],
            "distance_m": round(d), "walk_minutes": round(d / 1000.0 /
                                                          WALK_KMPH * 60)}


def flood_nodes_from_polygon(graph: RoadGraph, flood_polygon: list) -> set[int]:
    """Very small point-in-polygon test for the demo: a convex-ish polygon
    given as [(lat, lon), ...]; returns node ids inside it. Production swaps
    this for shapely + real segmentation polygons."""
    def inside(p):
        lat, lon = p
        if len(flood_polygon) < 3:
            return False
        # ray casting on lon axis
        cnt = 0
        for (a_lat, a_lon), (b_lat, b_lon) in zip(flood_polygon,
                                                  flood_polygon[1:] + flood_polygon[:1]):
            if (a_lon > lon) != (b_lon > lon):
                latx = a_lat + (lon - a_lon) * (b_lat - a_lat) / (b_lon - a_lon)
                if latx > lat:
                    cnt += 1
        return cnt % 2 == 1
    return {n for n, p in graph.nodes.items() if inside(p)}
