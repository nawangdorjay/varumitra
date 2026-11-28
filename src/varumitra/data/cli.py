"""VaruMitra data collection CLI.

Usage:
    PYTHONPATH=src python3 -m varumitra.data.cli all --config configs/dhemaji.yaml
    varumitra-collect hydro|satellite|osm|all [--config PATH] [--force]
"""

from __future__ import annotations

import argparse

from ..config import load_config
from . import collect_hydro, collect_osm, collect_sentinel2


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(prog="varumitra-collect",
                                     description="Collect VaruMitra raw data")
    parser.add_argument("target", choices=["hydro", "satellite", "osm", "all"])
    parser.add_argument("--config", default=None, help="district YAML config path")
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    print(f"VaruMitra data collection - {cfg.district.label}")

    if args.target in ("hydro", "all"):
        collect_hydro.run(cfg, force=args.force)
    if args.target in ("satellite", "all"):
        collect_sentinel2.run(cfg, force=args.force)
    if args.target in ("osm", "all"):
        collect_osm.run(cfg, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
