"""Rebuild the current season's dataset (data/dataset/<season>/) from the FPL API.

Thin wrapper: the builders live in fpl_model.sources.season, where the v2
model and `fpl advise` use them too.

Usage:  uv run python scripts/build_dataset.py [--workers 8] [--out DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fpl_model import api
from fpl_model.sources import season


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    boot, fixtures = api.fetch_bootstrap(), api.fetch_fixtures()
    api.snapshot(bootstrap=boot, fixtures=fixtures)  # keep the daily series going
    dest = season.refresh(boot, fixtures, dest=args.out, workers=args.workers)
    print(f"done -> {dest}")


if __name__ == "__main__":
    main()
