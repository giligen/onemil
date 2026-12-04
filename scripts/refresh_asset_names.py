#!/usr/bin/env python3
"""Refresh data/research/orb_asset_names.csv (symbol,name) from Alpaca active us_equity assets.

The shared symbol->name file feeds the ORB dedup name-derived wrapper families (BT, parity and live;
docs/orb_wrapper_family_from_name_20261204.md). Atomic write; refuses (exit 2, file untouched) under 5,000 rows.
"""
from __future__ import annotations

import csv
import logging
import os
import sys
from typing import List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trading.orb_correlation import ASSET_NAMES_PATH  # noqa: E402

logger = logging.getLogger("refresh_asset_names")
MIN_ROWS = 5000


def collect_rows(client) -> List[Tuple[str, str]]:
    """Sorted (symbol, name) rows for every asset with both fields, via the client's enum-gap-tolerant fetch."""
    rows = {}
    for a in client.get_assets_tolerant():
        sym, name = getattr(a, 'symbol', None), getattr(a, 'name', None)
        if sym and isinstance(name, str) and name.strip():
            rows[str(sym)] = name.strip()
    return sorted(rows.items())


def write_atomic(rows: List[Tuple[str, str]], path: str) -> None:
    """Write `symbol,name` rows to a temp file and os.replace it onto `path`."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['symbol', 'name'])
        w.writerows(rows)
    os.replace(tmp, path)


def refresh(client, path: str = ASSET_NAMES_PATH) -> int:
    """Fetch and write; return 0 on success, 2 (file untouched, ERROR) when fewer than MIN_ROWS rows came back."""
    rows = collect_rows(client)
    if len(rows) < MIN_ROWS:
        logger.error("refresh_asset_names: only %d rows (< %d) — fetch incomplete, %s left untouched",
                     len(rows), MIN_ROWS, path)
        return 2
    write_atomic(rows, path)
    print(f"wrote {len(rows)} rows to {path}")
    return 0


def main(argv: Optional[list] = None) -> int:
    """CLI entry: build the ORB paper client from env and refresh the file."""
    from dotenv import load_dotenv
    from data_sources.alpaca_client import AlpacaClient
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env'))
    key, sec = os.getenv("ALPACA_ORB_API_KEY"), os.getenv("ALPACA_ORB_API_SECRET")
    if not key or not sec:
        logger.error("refresh_asset_names: ALPACA_ORB_API_KEY/SECRET missing")
        return 2
    return refresh(AlpacaClient(key, sec, paper=True))


if __name__ == "__main__":
    sys.exit(main())
