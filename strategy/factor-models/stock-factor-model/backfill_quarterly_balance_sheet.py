#!/usr/bin/env python3
"""
backfill_quarterly_balance_sheet.py
====================================

Adds `quarterly_balance_sheet` to an existing fundamentals pickle.

Why this exists
---------------
yfinance's `.balance_sheet` property returns the **last fiscal year only**, while
its `info.*` fields reflect the **latest quarter**. Before the v2 rewrite the
pipeline therefore mixed two vintages inside a single score: `Debt/Equity` came
from a current vendor field while `Equity Multiplier` was computed from a
balance sheet up to two quarters old. Measured on the 141-name universe, the
vendor D/E and the model's own D/E disagreed by more than 10% for 54% of names
and more than 100% for 6%.

`data_collection.py` now fetches `quarterly_balance_sheet` on every run. This
script exists for the one-time upgrade of an existing cache: it fetches only
the missing statement and rewrites the pickle, instead of re-downloading every
statement for every ticker.

Usage
-----
    python3 backfill_quarterly_balance_sheet.py                    # newest pickle
    python3 backfill_quarterly_balance_sheet.py --pickle data/fundamentals_2026-10-20.pkl
    python3 backfill_quarterly_balance_sheet.py --throttle 1.5

The original pickle is copied to `<name>.bak.pkl` before it is rewritten.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import time

import pandas as pd
import yfinance as yf

try:
    yf.config.multi_thread = False
except AttributeError:
    pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--pickle", default="", help="explicit pickle path (default: newest)")
    ap.add_argument("--throttle", type=float, default=1.2,
                    help="seconds between ticker fetches")
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()

    if args.pickle:
        path = args.pickle
    else:
        files = sorted(glob.glob(os.path.join(args.data_dir, "fundamentals_*.pkl")))
        if not files:
            print(f"No fundamentals_*.pkl in {args.data_dir}")
            return 2
        path = max(files, key=os.path.getctime)
    print(f"Target pickle: {path}")

    data = pd.read_pickle(path)
    print(f"  - {len(data)} tickers")

    already = sum(1 for v in data.values()
                  if v.get("quarterly_balance_sheet") is not None
                  and not getattr(v.get("quarterly_balance_sheet"), "empty", True))
    print(f"  - {already} already have a quarterly balance sheet")

    todo = [t for t, v in data.items()
            if not (v.get("quarterly_balance_sheet") is not None
                    and not getattr(v.get("quarterly_balance_sheet"), "empty", True))]
    if not todo:
        print("  - Nothing to do.")
        return 0

    backup = path.replace(".pkl", ".bak.pkl")
    shutil.copy2(path, backup)
    print(f"  - Backup written to {os.path.basename(backup)}")

    failures = []
    t0 = time.time()
    for i, t in enumerate(todo, 1):
        got = False
        for attempt in range(1, args.retries + 1):
            try:
                qbs = yf.Ticker(t).quarterly_balance_sheet
                if qbs is not None and not getattr(qbs, "empty", True):
                    data[t]["quarterly_balance_sheet"] = qbs
                    as_of = str(pd.Timestamp(qbs.columns[0]))[:10]
                    data[t].setdefault("as_of", {})
                    data[t]["as_of"]["quarterly_balance_sheet"] = as_of
                    got = True
                    break
            except Exception as e:
                if attempt < args.retries:
                    time.sleep(1.5 * attempt)
                    continue
                failures.append((t, f"{type(e).__name__}: {str(e)[:80]}"))
        if not got and t not in [x[0] for x in failures]:
            failures.append((t, "empty response"))
        if i % 20 == 0 or i == len(todo):
            print(f"    [{i}/{len(todo)}] {time.time() - t0:.0f}s elapsed, "
                  f"{len(failures)} failed so far")
        time.sleep(args.throttle)

    pd.to_pickle(data, path)
    print(f"  - Rewrote {path}")

    n_q = sum(1 for v in data.values()
              if v.get("quarterly_balance_sheet") is not None
              and not getattr(v.get("quarterly_balance_sheet"), "empty", True))
    print(f"  - {n_q}/{len(data)} tickers now have a quarterly balance sheet")
    if failures:
        print(f"  - {len(failures)} failures:")
        for t, e in failures[:15]:
            print(f"      {t}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
