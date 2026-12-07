#!/usr/bin/env python3
"""Run stock data collection, fundamental screening and quantitative ranking."""
from __future__ import annotations

import argparse
import os
import sys

from config_loader import load_config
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
        default=None,
        help="Override data_collection.output_dir from the config.",
    )
    args = parser.parse_args()

    if not os.path.exists(args.config):
        sys.exit(f"Config not found: {args.config}")

    cfg = load_config(args.config, args.data_dir)
    data_dir = cfg["data_collection"]["output_dir"]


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
            output_dir=data_dir,
            prices_filename=cfg["data_collection"]["prices_filename"],
            refresh=args.refresh,
        )
    if args.phase in ("2", "all"):
        run_fundamental_screening(args.config, data_dir=data_dir)
    if args.phase in ("3", "all"):
        run_quant_factor_analysis(args.config, data_dir=data_dir)

    print(f"\nDone. Ranking: {os.path.join(data_dir, cfg['quant_factor_analysis']['final_ranked_filename'])}")
    print("  (best first; read the quality flags in fundamental_quality.csv before using it)")


if __name__ == "__main__":
    main()
