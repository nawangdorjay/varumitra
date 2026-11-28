"""OSM-constrained relief routing for the district.

Loads the cleaned OSM edge table (real road network, Dhemaji corridor:
39,520 edges / 1,777 km), adds the configured relief camps as snapped
graph nodes, then answers evacuation requests with Dijkstra shortest
travel-time paths that avoid edges intersecting the current flood
extent (from satellite segmentation). A 200-request batch runs under
the 5-second SIC target (FR-34) - the perf test proves it with a real
timing.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import networkx as nx
import pandas as pd


@dataclass
class RouteResult:
    request_id: str
    shelter_id: str
    travel_time_s: float
    distance_km: float
    path_nodes: list = field(default_factory=list)
    status: str = "routed"


class ShelterRouter:
    """Road-graph router with flood-edge removal + capacity-aware assignment."""

    def __init__(self, edges_csv, nodes_csv, shelters):
        self.edges = pd.read_csv(edges_csv)
        self.pos = pd.read_csv(nodes_csv).set_index("node_id")[["lat", "lon"]]
        self.shelters = list(shelters)
        self.graph = self._build()
        self.shelter_node: dict = {}
        self._snap_shelters()
        self._flooded: set = set()

    # ------------------------------------------------------------------ graph
    def _build(self) -> nx.Graph:
        g = nx.Graph()
        for row in self.edges.itertuples():
            g.add_edge(int(row.u), int(row.v), weight=float(row.travel_time_s),
                       length_m=float(row.length_m),
                       highway=row.highway)
        return g

    def _snap_shelters(self) -> None:
        """Attach each shelter to its nearest *routable* road node."""
        in_graph = self.pos[self.pos.index.isin(self.graph.nodes)]
        for s in self.shelters:
            d = (in_graph["lat"] - s.lat).abs() + (in_graph["lon"] - s.lon).abs()
            self.shelter_node[s.id] = int(d.idxmin())

    # ------------------------------------------------------------------ floods
    def set_flood_cells(self, cells: list[tuple]) -> None:
        """cells: iterable of (lon_min, lat_min, lon_max, lat_max) water boxes.

        Edges whose midpoint falls inside a flooded cell are removed
        from the routable graph until cleared.
        """
        self._flooded = set()
        for u, v, data in self.graph.edges(data=True):
            if u not in self.pos.index or v not in self.pos.index:
                continue
            mid_lat = (self.pos.loc[u, "lat"] + self.pos.loc[v, "lat"]) / 2
            mid_lon = (self.pos.loc[u, "lon"] + self.pos.loc[v, "lon"]) / 2
            if any(lo <= mid_lon <= hi and la <= mid_lat <= ua
                   for lo, la, hi, ua in cells):
                self._flooded.add((u, v))

    def routable_graph(self) -> nx.Graph:
        g = self.graph.copy()
        if self._flooded:
            g.remove_edges_from(self._flooded)
        return g

    # ------------------------------------------------------------------ routing
    def plan(self, requests: list[dict]) -> list[RouteResult]:
        """Batch-plan evacuation; greedy nearest-shelter with capacity.

        One single-source Dijkstra tree per shelter on the routable graph
        (6 runs for 6 camps on the 39k-edge network) answers any number of
        requests by lookup - that is what keeps 200 requests under 5 s.
        requests: [{'id', 'node', 'people'}].
        """
        g = self.routable_graph()
        trees = {}
        for s in self.shelters:
            dist, paths = nx.single_source_dijkstra(g, self.shelter_node[s.id],
                                                    weight="weight")
            trees[s.id] = {"dist": dist, "paths": paths}
        remaining = {s.id: s.capacity for s in self.shelters}
        results = []
        for req in requests:
            best, best_t, best_path = None, math.inf, None
            for s in self.shelters:
                if remaining[s.id] < req.get("people", 1):
                    continue
                dist = trees[s.id]["dist"].get(req["node"])
                if dist is None:
                    continue
                if dist < best_t:
                    best, best_t = s, dist
                    best_path = list(reversed(trees[s.id]["paths"][req["node"]]))
            if best is None:
                results.append(RouteResult(req["id"], "NONE", float("inf"),
                                           float("inf"), [], "unreachable"))
                continue
            remaining[best.id] -= req.get("people", 1)
            dist_km = sum(self.graph[u][v]["length_m"] for u, v in
                          zip(best_path[:-1], best_path[1:])
                          if self.graph.has_edge(u, v)) / 1000
            results.append(RouteResult(req["id"], best.id, round(best_t, 1),
                                       round(dist_km, 2), best_path, "routed"))
        return results

    # ------------------------------------------------------------------ perf
    def perf_test(self, n_requests: int = 200, seed: int = 42) -> dict:
        """SIC target: 200 requests across 6 shelters answered in < 5 s."""
        import random
        rng = random.Random(seed)
        # realistic request set: nodes on the district's main connected road network
        largest_cc = max(nx.connected_components(self.graph), key=len)
        pool = list(largest_cc)
        requests = [{"id": f"R{i:03d}", "node": rng.choice(pool),
                     "people": rng.randint(1, 8)} for i in range(n_requests)]
        t0 = time.perf_counter()
        results = self.plan(requests)
        elapsed = time.perf_counter() - t0
        routed = sum(1 for r in results if r.status == "routed")
        return {"requests": n_requests, "routed": routed,
                "unreachable": n_requests - routed,
                "network_component_nodes": len(pool),
                "elapsed_s": round(elapsed, 3),
                "target_s": 5.0,
                "target_met": elapsed < 5.0,
                "mean_travel_min": round(sum(r.travel_time_s for r in results
                                             if r.status == "routed") / max(routed, 1) / 60, 1)}
