"""Collect the district road network from the OpenStreetMap API 0.6.

The public ``/api/0.6/map`` endpoint caps each request at 50,000
elements, so the configured bbox is tiled into cells (default
0.1 degrees); any cell that overflows the limit is recursively split
into four quadrants. Cells are stored gzipped as raw XML (provenance)
and merged into a parsed, typed road dataset (nodes + tagged ways).
The public API fairness policy is respected with a pause between
requests.
"""

from __future__ import annotations

import gzip
import io
import pathlib
import xml.etree.ElementTree as ET

import pandas as pd

from .net import new_session, rate_limit_guard, write_manifest

OSM_API = "https://api.openstreetmap.org/api/0.6/map"
NODE_LIMIT_TRIGGER = "too many nodes"


def _cells(bbox: tuple, cell_deg: float):
    """Tile a bbox into square cells."""
    x0, y0, x1, y1 = bbox
    xs = _axis(x0, x1, cell_deg)
    ys = _axis(y0, y1, cell_deg)
    for x in xs[:-1]:
        for y in ys[:-1]:
            yield (round(x, 4), round(y, 4),
                   round(min(x + cell_deg, x1), 4), round(min(y + cell_deg, y1), 4))


def _axis(a: float, b: float, step: float) -> list:
    values = [a]
    while values[-1] + step < b - 1e-6:
        values.append(round(values[-1] + step, 4))
    values.append(b)
    return values


def fetch_cell(session, bbox: tuple, pause_s: float) -> bytes:
    """Fetch one cell; on the 50k-node overflow, split into quadrants."""
    resp = session.get(OSM_API, params={"bbox": ",".join(f"{v:.4f}" for v in bbox)},
                       timeout=120)
    if resp.status_code == 400 and NODE_LIMIT_TRIGGER in resp.text.lower():
        rate_limit_guard(pause_s)
        x0, y0, x1, y1 = bbox
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        parts = [fetch_cell(session, (x0, y0, mx, my), pause_s),
                 fetch_cell(session, (mx, y0, x1, my), pause_s),
                 fetch_cell(session, (x0, my, mx, y1), pause_s),
                 fetch_cell(session, (mx, my, x1, y1), pause_s)]
        return _merge_xml(parts)
    resp.raise_for_status()
    return resp.content


def _merge_xml(parts: list) -> bytes:
    """Merge multiple <osm> XML docs into one (nodes + ways de-duplicated)."""
    seen_nodes, seen_ways, root = set(), set(), None
    for raw in parts:
        tree = ET.parse(io.BytesIO(raw))
        r = tree.getroot()
        if root is None:
            root = ET.Element("osm", dict(r.attrib))
        for child in r:
            ident = (child.tag, child.get("id"))
            if child.tag == "node" and ident not in seen_nodes:
                seen_nodes.add(ident)
                root.append(child)
            elif child.tag == "way" and ident not in seen_ways:
                seen_ways.add(ident)
                root.append(child)
    return ET.tostring(root, encoding="utf-8")


def parse_osm_xml(raw: bytes) -> tuple:
    """Parse OSM XML -> (nodes_df, ways_df, way_nodes_df)."""
    root = ET.parse(io.BytesIO(raw)).getroot()
    nodes, ways, way_nodes = [], [], []
    node_pos = {}
    for n in root.findall("node"):
        nid = int(n.get("id"))
        node_pos[nid] = (float(n.get("lat")), float(n.get("lon")))
        nodes.append({"node_id": nid, "lat": node_pos[nid][0], "lon": node_pos[nid][1]})
    for w in root.findall("way"):
        wid = int(w.get("id"))
        tags = {t.get("k"): t.get("v") for t in w.findall("tag")}
        nds = [int(nd.get("ref")) for nd in w.findall("nd")]
        if "highway" in tags:
            ways.append({"way_id": wid, "highway": tags["highway"],
                         "name": tags.get("name", ""), "nodes": len(nds)})
            for seq, nid in enumerate(nds):
                if nid in node_pos:
                    way_nodes.append({"way_id": wid, "seq": seq, "node_id": nid})
    return pd.DataFrame(nodes), pd.DataFrame(ways), pd.DataFrame(way_nodes)


def run(cfg, force: bool = False) -> dict:
    """Collect + parse the OSM road network for the configured bbox."""
    session = new_session()
    cells_dir = cfg.paths.raw / "osm" / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    osm_cfg = cfg.osm

    cell_list = list(_cells(osm_cfg.bbox, osm_cfg.cell_deg))
    print(f"OSM: fetching {len(cell_list)} cells for bbox {osm_cfg.bbox}")

    merged = None
    for i, cell in enumerate(cell_list):
        gz_path = cells_dir / f"cell_{i:03d}.xml.gz"
        if gz_path.exists() and not force:
            raw = gzip.decompress(gz_path.read_bytes())
            print(f"  cell {i + 1}/{len(cell_list)} cached")
        else:
            raw = fetch_cell(session, cell, osm_cfg.request_pause_s)
            gz_path.write_bytes(gzip.compress(raw))
            print(f"  cell {i + 1}/{len(cell_list)} fetched "
                  f"({len(raw) // 1024} KB raw, gz {gz_path.stat().st_size // 1024} KB)")
            rate_limit_guard(osm_cfg.request_pause_s)
        merged = _merge_xml([merged, raw]) if merged else raw

    merged_gz = cfg.paths.raw / "osm" / "district_map.xml.gz"
    merged_gz.write_bytes(gzip.compress(merged))
    write_manifest(merged_gz, source=OSM_API,
                   license="OpenStreetMap (ODbL) - (c) OpenStreetMap contributors")

    nodes, ways, way_nodes = parse_osm_xml(merged)
    nodes.to_csv(cfg.paths.raw / "osm" / "nodes.csv", index=False)
    ways.to_csv(cfg.paths.raw / "osm" / "ways.csv", index=False)
    way_nodes.to_csv(cfg.paths.raw / "osm" / "way_nodes.csv", index=False)

    catalog = cfg.paths.catalog / "osm_catalog.csv"
    pd.DataFrame([{"nodes": len(nodes), "tagged_ways": len(ways),
                   "way_node_refs": len(way_nodes),
                   "highway_classes": ways.highway.nunique() if len(ways) else 0}]
                 ).to_csv(catalog, index=False)
    print(f"OSM merged: {len(nodes)} nodes, {len(ways)} road ways "
          f"({ways.highway.nunique() if len(ways) else 0} classes)")
    return {"nodes": len(nodes), "ways": len(ways), "refs": len(way_nodes)}
