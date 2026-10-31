#!/usr/bin/env python3
"""Run V3 on every CSV in a directory. One output folder per CSV.

v1.1: added --retry-on-rate-limit and sleep between CSVs. yfinance throttles
~50 requests/min; running 11 sectors back-to-back was hitting it.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in-dir", type=Path, required=True,
                   help="Folder containing the CSVs (e.g. ./sector_csvs)")
    p.add_argument("--out-dir", type=Path, required=True,
                   help="Folder under which a subfolder per CSV is created")
    p.add_argument("--project-dir", type=Path,
                   default=Path(__file__).resolve().parent,
                   help="ETFFactorV3 root (defaults to this script's dir)")
    p.add_argument("--sectors", nargs="*", default=None,
                   help="Only process these sectors (by CSV stem); default = all")
    p.add_argument("--pre-sleep", type=float, default=2.0,
                   help="Seconds to sleep before each run (default 2.0)")
    p.add_argument("--max-retries", type=int, default=2,
                   help="Retries on rate-limit failures (default 2)")
    args = p.parse_args()

    in_dir = args.in_dir.expanduser()
    out_root = args.out_dir.expanduser()
    project = args.project_dir.expanduser()

    if not in_dir.is_dir():
        sys.exit(f"Input dir not found: {in_dir}")
    out_root.mkdir(parents=True, exist_ok=True)

    csvs = sorted(in_dir.glob("*.csv"))
    if args.sectors:
        wanted = set(args.sectors)
        csvs = [c for c in csvs if c.stem in wanted]
    if not csvs:
        sys.exit(f"No .csv files matched in {in_dir}")

    print(f"Found {len(csvs)} CSV file(s) in {in_dir}")
    overall_rc = 0
    for csv in csvs:
        sector = csv.stem                              # e.g. "Communications"
        sub = out_root / sector
        sub.mkdir(parents=True, exist_ok=True)
        rankings_csv = sub / f"{sector}_rankings.csv"
        excluded_csv = sub / f"{sector}_excluded.csv"
        plot_dir = sub / "plots"

        print(f"\n{'=' * 70}\n[{sector}]  {csv.name}  →  {sub}\n{'=' * 70}")
        if args.pre_sleep > 0:
            time.sleep(args.pre_sleep)
        cmd = [
            sys.executable, "main.py",
            "--csv-in", str(csv),
            "--csv-out", str(rankings_csv),
            "--csv-excluded-out", str(excluded_csv),
            "--plot-dir", str(plot_dir),
        ]
        rc = 1
        for attempt in range(1, args.max_retries + 2):
            rc = subprocess.run(cmd, cwd=project).returncode
            if rc == 0:
                break
            backoff = 30 * attempt
            print(f"  [{sector}] attempt {attempt} failed rc={rc}; sleeping {backoff}s and retrying")
            time.sleep(backoff)
        if rc:
            print(f"  !!! [{sector}] returned {rc} after {args.max_retries + 1} attempts")
            overall_rc = rc if not overall_rc else overall_rc
        else:
            print(f"  ✓ [{sector}] ranked → {rankings_csv.name}")
    print(f"\nDone. Overall RC={overall_rc}.")
    sys.exit(overall_rc)


if __name__ == "__main__":
    main()
