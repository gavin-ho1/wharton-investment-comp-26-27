#!/usr/bin/env python3
"""
main.py
=======

Entry point for the stock-only FactorModel pipeline.

End-to-end flow:
  Phase 1: read a ticker CSV -> fetch prices + fundamentals -> write data/
  Phase 2: fundamental screen -> Fundamental_Score per ticker
  Phase 3: quant factors -> Quant_Score per ticker

Usage
-----
    python main.py --tickers my_stocks.csv            # all three phases
    python main.py --tickers my_stocks.csv --phase 1  # data collection only
    python main.py --tickers my_stocks.csv --phase 2  # fundamental screen
    python main.py --tickers my_stocks.csv --phase 3  # quant factors
    python main.py --tickers my_stocks.csv --refresh  # bypass today's cache
    python main.py --tickers my_stocks.csv --config my.yaml

Ticker CSV format
-----------------
Header row 'tickers', one ticker per row:

    tickers
    AAPL
    MSFT
    TSLA
    PLTR

Lines starting with '#' are ignored. The first column with name 'tickers'
(case-insensitive) is used; extra columns are ignored.

Prerequisites
-------------
- yfinance, pandas, numpy, PyYAML installed (`pip install -r requirements.txt`)
- Internet access for the yfinance fetch (Phase 1 only; Phase 2/3 are local)
"""
from __future__ import annotations

import argparse
import os
import sys

from data_collection import run_data_collection
from fundamental_screening import run_fundamental_screening
from quant_factor_analysis import run_quant_factor_analysis


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Stock-only factor model pipeline. "
            "Takes a ticker list, fetches data, runs fundamental + quant screens."
        ),
    )
    parser.add_argument(
        "--tickers",
        default="",
        help="CSV with header 'tickers', one ticker per row.",
    )
    parser.add_argument(
        "--symbols",
        default="",
        help="Inline comma/space-separated ticker list, as an alternative to --tickers. "
             "Handy for a quick test; a CSV is better for a real universe.",
    )
    parser.add_argument(
        "--phase",
        choices=["1", "2", "3", "all"],
        default="all",
        help="Which phase to run (default: all).",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-fetch of fundamentals even if today's cache exists.",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Where Phase 1 writes its outputs and Phases 2/3 read from "
             "(default: data).",
    )
    args = parser.parse_args()

    if not os.path.exists(args.config):
        sys.exit(f"Config not found: {args.config}")

    # A ticker list comes either from --tickers (CSV) or --symbols (inline).
    tickers_csv = args.tickers
    if not tickers_csv and args.symbols:
        import tempfile
        raw = [s.strip().upper() for s in args.symbols.replace(",", " ").split()]
        raw = [s for s in raw if s]
        if not raw:
            sys.exit("--symbols was given but contained no tickers")
        handle = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False)
        handle.write("tickers\n" + "\n".join(raw) + "\n")
        handle.close()
        tickers_csv = handle.name
        print(f"  - Using inline ticker list ({len(raw)} names): {', '.join(raw)}")
    if not tickers_csv:
        sys.exit("One of --tickers or --symbols is required.")

    if args.phase in ("1", "all"):
        run_data_collection(
            tickers_csv=tickers_csv,
            output_dir=args.data_dir,
            refresh=args.refresh,
        )
    if args.phase in ("2", "all"):
        run_fundamental_screening(args.config, data_dir=args.data_dir)
    if args.phase in ("3", "all"):
        run_quant_factor_analysis(args.config, data_dir=args.data_dir)

    print(f"\nDone. Ranking: {os.path.join(args.data_dir, 'final_ranked.txt')}")
    print("  (best first; read the quality flags in fundamental_quality.csv before using it)")


if __name__ == "__main__":
    main()