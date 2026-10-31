"""Cross-check the model's ranking against Morningstar Medalist Ratings.

Morningstar's Medalist Rating is the closest thing the industry has to an
institutional standard for "is this a good ETF", and for PASSIVE strategies
its inputs map almost one-for-one onto this model's dimensions:

    Morningstar Medalist (passive)          This model
    ---------------------------------       ----------------------------------
    Price (fees vs category)                 `cost`   — expense ratio + all-in cost
    Index quality                            `index_quality` — factor-model fit
    Likelihood of beating category peers     `alpha` — implementation alpha
                                             `tracking_quality` — cash drag, TE

Morningstar's own wording for passive vehicles: funds and ETFs with the top
ratings are "expected to deliver alpha that exceeds the lesser of the
category median net alpha, or zero, over the long term".

This module compares the two rankings. It is a sanity check on whether the
model agrees with how the industry actually distinguishes good ETFs from
mediocre ones — not a claim that either is right.

Usage:
    python3 medalist_check.py --medalist medalist.csv --csv-out rankings.csv
"""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from validation import spearman

logger = logging.getLogger(__name__)

# Gold > Silver > Bronze > Neutral > Negative
TIER_SCORE: Dict[str, int] = {
    "gold": 5, "silver": 4, "bronze": 3, "neutral": 2, "negative": 1,
}


def normalise_tier(value: str) -> Optional[str]:
    if value is None:
        return None
    v = str(value).strip().lower()
    for tier in TIER_SCORE:
        if tier in v:
            return tier
    return None


def load_medalist(path: Path) -> Dict[str, str]:
    """Load a ticker -> rating CSV. Accepts a `ticker,rating` two-column file."""
    out: Dict[str, str] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            keys = {k.lower(): k for k in row}
            tk = None
            for cand in ("ticker", "symbol", "fund"):
                if cand in keys:
                    tk = (row[keys[cand]] or "").strip().upper()
                    break
            if not tk:
                continue
            rating = None
            for cand in ("medalist", "medalist_rating", "rating", "medal"):
                if cand in keys:
                    rating = row[keys[cand]]
                    break
            tier = normalise_tier(rating)
            if tier:
                out[tk] = tier
    return out


def _ticker_col(df: pd.DataFrame) -> str:
    """Find the ticker column whatever case the file uses."""
    for c in df.columns:
        if str(c).strip().lower() in ("ticker", "symbol", "fund"):
            return c
    raise KeyError(f"no ticker column in {list(df.columns)[:10]}")


def compare(rankings: pd.DataFrame, medalist: Dict[str, str], *,
            top_n: int = 5) -> pd.DataFrame:
    """Join the model ranking with the Medalist tiers and score the agreement.

    `rankings` must have a ticker column and a `rank` column.
    """
    if rankings is None or rankings.empty:
        return pd.DataFrame()
    df = rankings.copy()
    tk = _ticker_col(df)
    df["ticker"] = df[tk].astype(str).str.strip().str.upper()
    if "rank" not in df.columns:
        for c in df.columns:
            if str(c).strip().lower() == "rank":
                df = df.rename(columns={c: "rank"})
                break
    if "rank" in df.columns:
        df["rank"] = pd.to_numeric(df["rank"], errors="coerce")
        df = df.sort_values(["rank", "ticker"], na_position="last")
    df["medalist"] = df["ticker"].map(medalist)
    df["medalist_score"] = df["medalist"].map(lambda t: TIER_SCORE.get(t, np.nan))

    both = df.dropna(subset=["rank", "medalist_score"])
    out = {
        "n_ranked": int(df["rank"].notna().sum()),
        "n_with_medalist": int(df["medalist"].notna().sum()),
        "n_comparable": len(both),
        # SIGN CONVENTION: rank 1 = the model's BEST fund, and the medalist
        # score is higher for a BETTER tier, so the raw correlation between
        # "rank number" and "medalist tier" is NEGATIVE when the two agree.
        # Negate it so that positive = the model agrees with Morningstar.
        "spearman_agreement": (spearman(-both["rank"], both["medalist_score"])
                                if len(both) >= 3 else np.nan),
    }
    # Overlap of the model's top N with the Gold/Silver set.
    goldish = df[df["medalist"].isin(["gold", "silver"])]
    top = df[df["rank"].notna()].head(top_n)
    out["top_n"] = top_n
    out["model_top_n_tickers"] = ", ".join(top["ticker"].tolist())
    out["model_top_n_with_gold_or_silver"] = int(
        top["medalist"].isin(["gold", "silver"]).sum())
    out["model_top_n_gold_or_silver_share"] = (
        out["model_top_n_with_gold_or_silver"] / max(len(top), 1))
    out["all_gold_or_silver_tickers"] = ", ".join(goldish["ticker"].tolist())

    # The most interpretable statistic: does the model's TOP half contain
    # more institutionally-liked funds than its bottom half?
    if len(both) >= 6:
        cut = both["rank"].median()
        hi = both[both["rank"] <= cut]
        lo = both[both["rank"] > cut]
        out["top_half_gold_or_silver_share"] = float(
            (hi["medalist_score"] >= 4).mean()) if len(hi) else float("nan")
        out["bottom_half_gold_or_silver_share"] = float(
            (lo["medalist_score"] >= 4).mean()) if len(lo) else float("nan")
        out["top_half_mean_tier"] = float(hi["medalist_score"].mean()) if len(hi) else float("nan")
        out["bottom_half_mean_tier"] = float(lo["medalist_score"].mean()) if len(lo) else float("nan")
    return pd.DataFrame([out])


def format_report(comp: pd.DataFrame, detail: pd.DataFrame) -> str:
    lines = ["=== MORNINGSTAR MEDALIST CROSS-CHECK ==="]
    if comp.empty:
        lines.append("No comparable funds.")
        return "\n".join(lines)
    c = comp.iloc[0]
    lines.append(f"funds ranked by the model : {int(c['n_ranked'])}")
    lines.append(f"with a Medalist rating    : {int(c['n_with_medalist'])}")
    lines.append(f"comparable                : {int(c['n_comparable'])}")
    lines.append(f"Spearman agreement (model quality vs Medalist tier) = "
                 f"{c['spearman_agreement']:+.3f}   "
                 "(positive = the model agrees with Morningstar)")
    if "top_half_mean_tier" in c and c["top_half_mean_tier"] == c["top_half_mean_tier"]:
        lines.append("")
        lines.append(f"model's better half : mean Medalist tier "
                     f"{c['top_half_mean_tier']:.2f}, "
                     f"{c['top_half_gold_or_silver_share']:.0%} Gold/Silver")
        lines.append(f"model's worse half  : mean Medalist tier "
                     f"{c['bottom_half_mean_tier']:.2f}, "
                     f"{c['bottom_half_gold_or_silver_share']:.0%} Gold/Silver")
    lines.append("")
    lines.append(f"model's top {int(c['top_n'])}: {c['model_top_n_tickers']}")
    lines.append(f"  of which Gold/Silver  : "
                 f"{int(c['model_top_n_with_gold_or_silver'])} "
                 f"({c['model_top_n_gold_or_silver_share']:.0%})")
    lines.append(f"all Gold/Silver in universe: {c['all_gold_or_silver_tickers']}")
    if detail is not None and len(detail):
        lines.append("")
        lines.append("Side-by-side (model rank vs Medalist tier):")
        cols = ["ticker", "rank", "medalist"]
        for extra in ("Expense Ratio", "All-In Cost (bps)", "Adj R²",
                      "Exp. Return (fwd)", "Rank Stability"):
            if extra in detail.columns:
                cols.append(extra)
        show = detail[cols].dropna(subset=["medalist"])
        lines.append(show.to_string(index=False))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--medalist", type=Path, required=True,
                   help="CSV with ticker and medalist rating columns.")
    p.add_argument("--csv-out", type=Path, default=None,
                   help="The model's ranked CSV (from main.py --csv-out).")
    p.add_argument("--top-n", type=int, default=5)
    p.add_argument("--verbose", "-v", action="count", default=0)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING if not args.verbose else logging.INFO)

    medalist = load_medalist(args.medalist)
    logger.info("Loaded %d Medalist ratings", len(medalist))
    if args.csv_out is None:
        raise SystemExit("--csv-out is required (the model's ranked output)")
    rankings = pd.read_csv(args.csv_out)
    comp = compare(rankings, medalist, top_n=args.top_n)
    detail = rankings.copy()
    tk = _ticker_col(detail)
    detail["ticker"] = detail[tk].astype(str).str.strip().str.upper()
    if "rank" not in detail.columns:
        for c in detail.columns:
            if str(c).strip().lower() == "rank":
                detail = detail.rename(columns={c: "rank"})
                break
    if "rank" in detail.columns:
        detail["rank"] = pd.to_numeric(detail["rank"], errors="coerce")
        detail = detail.sort_values(["rank", "ticker"], na_position="last")
    detail["medalist"] = detail["ticker"].map(medalist)
    print(format_report(comp, detail))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
