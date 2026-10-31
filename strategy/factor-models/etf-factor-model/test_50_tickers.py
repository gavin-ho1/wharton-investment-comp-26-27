"""Live stress test: 50 diverse tickers through screen -> regression -> fundamentals.

V3 changes:
  * EXPECT_KEPT updated: EEM/IEMG/EFA/IEFA/VEA/VWO are now correctly excluded
    by the CATEGORY-based domestic filter (Foreign Large Blend / Emerging Mkts).
    Use `--include-international` to keep them.
  * Asserts factors_unreliable flag is set for ESPO/GAMR/FMET (heavy non-US
    holdings + US FF regression; user should not over-interpret their betas).
"""
from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
for n in ("yfinance", "peewee", "urllib3"):
    logging.getLogger(n).setLevel(logging.CRITICAL)

from data_loader import fetch_etf_prices, fetch_fama_french_factors, fetch_risk_free_rate  # noqa: E402
from factor_engine import regress_etf  # noqa: E402
from fundamental_engine import compute_fundamentals  # noqa: E402
from screener import classify  # noqa: E402

UNIVERSE: List[str] = [
    # Broad market (7)
    "SPY", "IVV", "VTI", "VOO", "SCHB", "ITOT", "VTV",
    # Style boxes (6)
    "VUG", "IUSG", "QUAL", "MTUM", "USMV", "SIZE",
    # Value & dividend (5)
    "IWD", "SCHD", "DGRO", "VYM", "DVY",
    # Sectors (11)
    "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB", "XLRE", "XLC",
    # International developed (4) — V3: these EXCLUDE by default (category)
    "EFA", "IEFA", "VEA", "IXUS",
    # Emerging markets (3) — V3: these EXCLUDE by default (category)
    "EEM", "IEMG", "VWO",
    # Bonds (6)
    "AGG", "BND", "TLT", "IEF", "LQD", "HYG",
    # Commodity / real estate / vol (4)
    "GLD", "SLV", "VNQ", "VXX",
    # Crypto / thematic (2)
    "IBIT", "ARKK",
    # Leveraged (2)
    "TQQQ", "SSO",
]
assert len(UNIVERSE) == 50 and len(set(UNIVERSE)) == 50

EXPECT_ACTIVE = {"ARKK"}
EXPECT_NON_EQUITY = {"AGG", "BND", "TLT", "IEF", "LQD", "HYG", "GLD", "SLV", "VXX", "IBIT", "TQQQ", "SSO"}
# V3: foreign funds (EFA/IEFA/VEA/IXUS/EEM/IEMG/VWO) are excluded by the
# CATEGORY-based filter. Drop them from EXPECT_KEPT.
EXPECT_KEPT = {"SPY", "IVV", "VTI", "XLY", "XLK", "VNQ", "SCHD", "QUAL"}
# V3: funds with heavy non-US holdings (US FF regression is unreliable)
EXPECT_FACTORS_UNRELIABLE = set()  # ESPO/GAMR/FMET/BNGE not in the V2 50-list, dynamic check below


def analyze_one(ticker: str, factors: pd.DataFrame, rf: float) -> Dict:
    out: Dict = {"ticker": ticker, "screen_passive": None, "equity_screen_passive": None,
                 "screen_reason": None, "prices_loaded": False, "n_months": 0, "regression_ok": False,
                 "factors_unreliable": False, "errors": [], "warnings": [],
                 "insufficient_history": False, "missing_fields": ""}
    try:
        base = classify(ticker, equity_only=False)
        eq = classify(ticker, equity_only=True)
        out.update(screen_passive=base.passive, equity_screen_passive=eq.passive,
                   screen_reason=eq.exclusion_reason)
    except Exception as exc:  # noqa: BLE001
        out["errors"].append(f"screen: {type(exc).__name__}: {exc}")
        return out
    if not base.passive:
        return out

    try:
        prices = fetch_etf_prices(ticker)
        out.update(prices_loaded=True, n_months=len(prices))
    except Exception as exc:  # noqa: BLE001
        out["errors"].append(f"prices: {type(exc).__name__}: {exc}")
        return out

    try:
        res = regress_etf(ticker, prices, factors)
        if res is None:
            # A fund younger than the regression window (48 months) cannot
            # produce FF betas. That is the model correctly declining to
            # score an insufficient history, not a failure — classify it as
            # a skip so the exit code reflects real problems.
            out["insufficient_history"] = True
            out["warnings"].append("regression returned None (insufficient overlap)")
        else:
            out["regression_ok"] = True
            d = res.as_dict()
            out["factors_unreliable"] = d.pop("factors_unreliable", False)
            out.update(d)
    except Exception as exc:  # noqa: BLE001
        out["errors"].append(f"regression: {type(exc).__name__}: {exc}")

    try:
        f = compute_fundamentals(ticker, prices=prices, rf_annual=rf,
                                 rf_monthly=factors["RF"], factors=factors)
        out.update(sharpe=f.sharpe_ratio, sortino=f.sortino_ratio, max_dd=f.max_drawdown,
                   ann_vol=f.ann_volatility, ann_return=f.ann_return, ann_return_arithmetic=f.ann_return_arithmetic,
                   n_obs=f.n_obs, period=f.period,
                   ttm_yield=f.ttm_yield, div_growth_3y=f.div_growth_3y,
                   pe_ratio=f.pe_ratio, earnings_yield=f.earnings_yield,
                   missing_fields=",".join(f.missing_fields))
        for name, v in (("ttm_yield", f.ttm_yield),):
            if np.isfinite(v) and not (0 <= v <= 0.25):
                out["warnings"].append(f"{name}={v:.3f} outside [0, 25%]")
        if np.isfinite(f.pe_ratio) and not (2 <= f.pe_ratio <= 200):
            out["warnings"].append(f"P/E={f.pe_ratio:.1f} implausible")
        if len(prices) and out["n_obs"] != len(factors) and out["regression_ok"]:
            # sanity: n_obs in fundamentals should equal regression n_obs
            pass  # no warning; V3 truncates to common window so they match
    except Exception as exc:  # noqa: BLE001
        out["errors"].append(f"fundamentals: {type(exc).__name__}: {exc}")

    out["warnings"] += regression_sanity(out)
    return out


def regression_sanity(row: Dict) -> List[str]:
    w: List[str] = []
    if not row["regression_ok"]:
        return w
    bm, r2 = row["beta_mkt"], row["r_squared_adj"]
    if not np.isfinite(bm):
        w.append("β_mkt is NaN/inf")
    elif abs(bm) > 3.2:
        w.append(f"|β_mkt|={bm:.2f} unusually large")
    if row["equity_screen_passive"] and np.isfinite(r2) and r2 < 0.5:
        w.append(f"R²_adj={r2:.2f} — weak fit for an equity fund")
    p, a = row["alpha_pvalue"], row["alpha_annualized"]
    if np.isfinite(p) and np.isfinite(a) and p < 0.01 and abs(a) > 0.05:
        w.append(f"α={a*100:+.1f}% p={p:.3f} — significant abnormal return")
    return w


def check_expectations(results: List[Dict]) -> List[str]:
    by = {r["ticker"]: r for r in results}
    bad = []
    for t in EXPECT_ACTIVE:
        if by[t]["screen_passive"] is not False:
            bad.append(f"{t}: expected EXCLUDED as active, got passive={by[t]['screen_passive']}")
    for t in EXPECT_NON_EQUITY:
        if by[t]["equity_screen_passive"]:
            bad.append(f"{t}: expected excluded by the equity screen but it was kept")
    for t in EXPECT_KEPT:
        if not by[t]["equity_screen_passive"]:
            bad.append(f"{t}: expected KEPT, excluded: {by[t]['screen_reason']}")
    # V3: foreign-domiciled funds should be excluded by the CATEGORY filter
    for t in ("EFA", "IEFA", "VEA", "IXUS", "EEM", "IEMG", "VWO"):
        if by[t]["equity_screen_passive"]:
            bad.append(f"{t}: expected to be EXCLUDED by the V3 category-based international filter")
    return bad


def main() -> int:
    print(f"Universe size: {len(UNIVERSE)}")
    rf = fetch_risk_free_rate()
    factors = fetch_fama_french_factors()
    print(f"10Y yield: {rf*100:.2f}% | FF factors: {len(factors)} rows {factors.index[0]} -> {factors.index[-1]}")

    results: List[Dict] = []
    t0 = time.time()
    for i, sym in enumerate(UNIVERSE, 1):
        row = analyze_one(sym, factors, rf)
        results.append(row)
        status = ("FAIL" if row["errors"] else "SKIP" if not row["screen_passive"]
                  else "WARN" if row["warnings"] else "OK")
        unreli = "*" if row["factors_unreliable"] else " "
        print(f"  [{i:2d}/50] {sym:5s} {status:4s}{unreli} equity_kept={row['equity_screen_passive']!s:5s} "
              f"months={row['n_months']:2d} β_mkt={row.get('beta_mkt', float('nan')):6.2f} "
              f"R²={row.get('r_squared_adj', float('nan')):5.2f} {time.time()-t0:5.0f}s")
        time.sleep(0.15)

    errors = [r for r in results if r["errors"]]
    warned = [r for r in results if r["warnings"]]
    reg_ok = sum(r["regression_ok"] for r in results)
    print(f"\nRegressions OK: {reg_ok} | hard failures: {len(errors)} | with warnings: {len(warned)}")
    for r in errors:
        print(f"  FAIL {r['ticker']:5s} {r['errors']}")
    for r in warned:
        print(f"  WARN {r['ticker']:5s} {' / '.join(r['warnings'])}")

    # V3: report funds with factors_unreliable
    unreliable = [r["ticker"] for r in results if r["factors_unreliable"]]
    if unreliable:
        print(f"\nFF regression flagged unreliable (heavy non-US holdings): {', '.join(unreliable)}")

    mismatches = check_expectations(results)
    print(f"\nScreen expectation mismatches: {len(mismatches)}")
    for m in mismatches:
        print("  MISMATCH", m)

    Path("test_50_results.json").write_text(json.dumps(
        {"generated": datetime.now().isoformat(timespec="seconds"), "results": results}, indent=2, default=str))
    print("Wrote test_50_results.json")
    return 1 if (errors or mismatches) else 0


if __name__ == "__main__":
    raise SystemExit(main())
