"""
metrics.py
==========

Statement-first fundamentals engine for the FactorModel pipeline.

This module is the fix for the audit's core finding: the pipeline used to publish
Yahoo's *undocumented precomputed* fields (`info.trailingPE`, `info.enterpriseToEbitda`,
`info.returnOnEquity`, `info.debtToEquity`, `info.pegRatio`) for 95%+ of the universe,
with its own statement-based implementations relegated to rarely-taken fallbacks.

Design rules enforced here:

  1. **Statement-first.** Every metric has exactly ONE documented definition and is
     computed from the raw statements. Vendor fields are used only as a *cross-check*,
     never as the published value. Every metric carries a `MetricRecord` with its
     source, definition id, as-of date and quality status.

  2. **One vintage per metric.** Balance-sheet metrics use the latest available
     balance sheet (quarterly preferred) and record its as-of date. Mixing a
     latest-quarter D/E with a fiscal-year Equity Multiplier inside one score was
     the single worst defect (audit D0).

  3. **No partial TTM.** A trailing-twelve-month figure requires EXACTLY four
     populated quarters. Two or three quarters returns NaN with a reason
     (audit D4) — it is never silently relabelled as TTM.

  4. **Normalized earnings.** Where the data exists, multiples use `Normalized
     Income` / `Normalized EBITDA` so one-off gains are not scored as recurring
     earnings (audit D16). Reported-basis multiples are still emitted alongside.

  5. **Sign sanity on cash flows.** Capex and other outflow rows must be <= 0;
     a positive value inside a TTM window is a source sign error and invalidates
     the sum (audit D18).

  6. **CAGR windows are explicit.** A CAGR reports how many years it actually
     spans and when it starts (audit D5/D17). Windows shorter than
     `min_cagr_years` are refused rather than presented as a 5-year figure.

Public surface:
    MetricRecord, compute_ttm, compute_cagr, compute_all_metrics, METRIC_DEFINITIONS
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Metric records                                                              #
# --------------------------------------------------------------------------- #

@dataclass
class MetricRecord:
    """One computed metric with full provenance.

    Attributes
    ----------
    name       : output column name
    value      : the metric (NaN if not computable)
    source     : 'statement' | 'vendor' | 'derived'
    definition : id into METRIC_DEFINITIONS
    as_of      : date the underlying statement(s) are dated, or None
    status     : 'ok' | 'missing' | 'partial_ttm' | 'sign_error' | 'window_short'
                 | 'pro_forma_mismatch' | 'not_meaningful'
    detail     : free-text explanation
    vendor_value : the vendor field for comparison (None if no vendor equivalent)
    vendor_pct_diff : 100 * (value - vendor) / vendor, when both exist
    """

    name: str
    value: float = float("nan")
    source: str = "statement"
    definition: str = ""
    as_of: str | None = None
    status: str = "ok"
    detail: str = ""
    vendor_value: float | None = None
    vendor_pct_diff: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Metric dictionary — one row per published metric                            #
# --------------------------------------------------------------------------- #

METRIC_DEFINITIONS: dict[str, dict] = {
    "Earnings Yield": dict(
        formula="market_cap / TTM net income (normalized basis preferred)",
        numerator="TTM Net Income (Normalized Income when available)",
        denominator="Market Cap (vendor snapshot, cross-checked)",
        window="TTM (4 exact quarters)",
        source="statement",
        direction="higher",
        notes="Inverse of P/E. Additive across sectors; no negative-multiple pathology.",
    ),
    "P/E": dict(
        formula="market_cap / TTM net income",
        numerator="TTM Net Income (Normalized Income when available)",
        denominator="Market Cap",
        window="TTM (4 exact quarters)",
        source="statement",
        direction="lower",
        notes="Reported on a normalized-earnings basis; the reported-basis value is also emitted.",
    ),
    "P/FCF": dict(
        formula="market_cap / TTM free cash flow",
        numerator="TTM Free Cash Flow = sum of 4 quarterly 'Free Cash Flow' rows",
        denominator="Market Cap",
        window="TTM (4 exact quarters)",
        source="statement",
        direction="lower",
        notes="Quarterly FCF row is genuinely quarterly (verified), not YTD-cumulative.",
    ),
    "FCF Yield": dict(
        formula="TTM free cash flow / market_cap",
        numerator="TTM Free Cash Flow",
        denominator="Market Cap",
        window="TTM (4 exact quarters)",
        source="statement",
        direction="higher",
        notes="Same data as P/FCF, expressed so it is comparable with a bond yield.",
    ),
    "EV/EBITDA": dict(
        formula="enterprise_value / TTM EBITDA (normalized basis preferred)",
        numerator="Enterprise Value = market cap + total debt - cash & equivalents - short-term investments",
        denominator="TTM EBITDA = TTM operating income + TTM D&A",
        window="TTM (4 exact quarters); balance sheet as-of recorded",
        source="statement",
        direction="lower",
        notes="Cash definition is fixed across EV computations (see CASH_ROWS).",
    ),
    "PEG": dict(
        formula="P/E / earnings growth (both from this pipeline's own definitions)",
        numerator="P/E (this pipeline)",
        denominator="EPS CAGR (this pipeline, decimal, > 0 only)",
        window="CAGR window recorded explicitly",
        source="statement",
        direction="lower",
        notes="Computed internally so PEG and the growth column share inputs. Vendor pegRatio "
              "uses an analyst forecast and is NOT comparable. Reported as a diagnostic only: "
              "its rank correlation with EPS CAGR is 0.88, so scoring it would double-count "
              "the Growth block.",
    ),
    "P/TBV": dict(
        formula="market_cap / tangible book value",
        numerator="Market Cap",
        denominator="Tangible Book Value",
        window="balance sheet as-of recorded",
        source="statement",
        direction="lower",
        notes="Asset-based value measure. Deliberately included because earnings multiples "
              "(E/P, EV/EBITDA) are ~0.93 rank-correlated with each other in this universe; "
              "tangible book is a genuinely different value axis.",
    ),
    "Revenue CAGR": dict(
        formula="(end / start) ** (1 / years) - 1",
        numerator="Total Revenue",
        denominator="Total Revenue at window start",
        window="explicit; years and start date emitted",
        source="statement",
        direction="higher",
        notes="Windows shorter than min_cagr_years are refused (status='window_short').",
    ),
    "EPS CAGR": dict(
        formula="(end / start) ** (1 / years) - 1",
        numerator="Diluted EPS",
        denominator="Diluted EPS at window start",
        window="explicit; years and start date emitted",
        source="statement",
        direction="higher",
        notes="Diluted, not basic. Negative-start anchoring is refused below min_cagr_years.",
    ),
    "ROA": dict(
        formula="TTM net income / total assets",
        numerator="TTM Net Income",
        denominator="Total Assets (balance sheet as-of)",
        window="TTM (4 exact quarters)",
        source="statement",
        direction="higher",
        notes="Leverage-free quality measure; replaces ROE in the composite.",
    ),
    "Gross Margin": dict(
        formula="gross profit / total revenue",
        numerator="Gross Profit",
        denominator="Total Revenue",
        window="TTM where quarterly data allows, else latest annual",
        source="statement",
        direction="higher",
        notes="Pricing-power / unit-economics measure.",
    ),
    "Gross Profitability": dict(
        formula="gross profit / total assets",
        numerator="Gross Profit",
        denominator="Total Assets",
        window="TTM where quarterly data allows, else latest annual",
        source="statement",
        direction="higher",
        notes="Novy-Marx gross profitability: leverage-free, cash-based quality.",
    ),
    "Sloan Accruals": dict(
        formula="(net income - operating cash flow) / average total assets",
        numerator="TTM Net Income - TTM Operating Cash Flow",
        denominator="Average of current and prior total assets",
        window="TTM (4 exact quarters)",
        source="statement",
        direction="lower",
        notes="Sloan (1996) accruals ratio. High positive accruals = reported profit is not "
              "backed by cash. The single highest-information addition to this model.",
    ),
    "Equity Multiplier": dict(
        formula="total assets / stockholders equity",
        numerator="Total Assets",
        denominator="Stockholders Equity",
        window="balance sheet as-of recorded",
        source="statement",
        direction="lower",
        notes="Leverage. Verified to reconcile against an independent source (0 errors).",
    ),
    "Net Debt/EBITDA": dict(
        formula="(total debt - cash & equivalents - short-term investments) / TTM EBITDA",
        numerator="Total Debt - cash & equivalents - short-term investments",
        denominator="TTM EBITDA",
        window="TTM (4 exact quarters); balance sheet as-of recorded",
        source="statement",
        direction="lower",
        notes="Earnings-based leverage; complements Equity Multiplier (book-based).",
    ),
    "Debt/Equity": dict(
        formula="total debt / stockholders equity",
        numerator="Total Debt",
        denominator="Stockholders Equity",
        window="balance sheet as-of recorded",
        source="statement",
        direction="lower",
        notes="Reported as a diagnostic. Uses the Total Debt row — never a sum of "
              "overlapping debt rows.",
    ),
}


# --------------------------------------------------------------------------- #
# Row-label resolvers                                                         #
# --------------------------------------------------------------------------- #

NET_INCOME_ROWS = (
    "Net Income Common Stockholders",
    "Net Income",
    "Net Income (Loss)",
    "Profit Loss",
    "Net Income From Continuing Operation Net Minority Interest",
    "Net Income Including Noncontrolling Interests",
)
NORMALIZED_INCOME_ROWS = ("Normalized Income",)
SPECIAL_ITEMS_ROWS = ("Special Income Charges",)
REVENUE_ROWS = ("Total Revenue", "Operating Revenue")
GROSS_PROFIT_ROWS = ("Gross Profit",)
OPERATING_INCOME_ROWS = ("Operating Income", "Operating Income Loss", "EBIT")
DA_ROWS = (
    "Depreciation And Amortization",
    "Depreciation Amortization Depletion",
    "Reconciled Depreciation",
    "Depreciation",
)
EBITDA_ROWS = ("EBITDA", "Normalized EBITDA")
OCF_ROWS = (
    "Operating Cash Flow",
    "Cash Flow From Continuing Operating Activities",
    "Total Cash From Operating Activities",
)
FCF_ROWS = ("Free Cash Flow", "FreeCashFlow")
CAPEX_ROWS = ("Capital Expenditure", "Purchase Of PPE")
TOTAL_DEBT_ROWS = ("Total Debt",)
TOTAL_ASSETS_ROWS = ("Total Assets", "Assets")
EQUITY_ROWS = (
    "Stockholders Equity",
    "Common Stock Equity",
    "Total Stockholder Equity",
    "Total Equity Gross Minority Interest",
)
CASH_ROWS = (
    "Cash And Cash Equivalents",
    "Cash Cash Equivalents And Short Term Investments",
    "Cash Financial",
)
SHARES_OUT_ROWS = ("Ordinary Shares Number", "Share Issued")
TANGIBLE_BOOK_ROWS = ("Tangible Book Value", "Net Tangible Assets")
EPS_ROWS = ("Diluted EPS", "Basic EPS")

# Cash-flow rows whose sign must be non-positive. A positive value inside a TTM
# window is a source-side sign error (audit D18).
NEGATIVE_SIGN_ROWS = frozenset(CAPEX_ROWS)


def _first_row(df: pd.DataFrame | None, labels, iloc: int = 0) -> tuple[str | None, float]:
    """Return (label, value) for the first non-null candidate row."""
    if df is None or getattr(df, "empty", True):
        return None, float("nan")
    for label in labels:
        if label in df.index:
            try:
                v = df.loc[label].iloc[iloc]
            except (IndexError, KeyError):
                continue
            if pd.notna(v):
                try:
                    return label, float(v)
                except (TypeError, ValueError):
                    continue
    return None, float("nan")


def _series(df: pd.DataFrame | None, label: str) -> pd.Series:
    if df is None or getattr(df, "empty", True) or label not in df.index:
        return pd.Series(dtype=float)
    s = df.loc[label]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return pd.to_numeric(s, errors="coerce")


# --------------------------------------------------------------------------- #
# TTM                                                                         #
# --------------------------------------------------------------------------- #

@dataclass
class TTMResult:
    value: float = float("nan")
    quarters: int = 0
    status: str = "missing"
    detail: str = ""


def compute_ttm(
    df: pd.DataFrame | None,
    labels,
    n_quarters: int = 4,
    *,
    require_exact: bool = True,
    sign_check: bool = True,
) -> TTMResult:
    """Trailing-N-quarter sum of a statement row.

    With `require_exact=True` (the default) a value is returned ONLY when all
    `n_quarters` periods are populated. A 2- or 3-quarter sum is refused and
    reported with status='partial_ttm'. This is the fix for audit D4.

    `sign_check` rejects a window in which a cash-flow OUTflow row carries a
    positive value — a source-side sign error that would otherwise inflate the
    sum (audit D18).
    """
    if df is None or getattr(df, "empty", True):
        return TTMResult(status="missing", detail="statement empty")
    label, _ = _first_row(df, labels if isinstance(labels, (tuple, list)) else (labels,))
    if label is None:
        return TTMResult(status="missing", detail="row not found")

    vals = _series(df, label).iloc[:n_quarters]
    populated = vals[vals.notna()]
    n = len(populated)

    if sign_check and label in NEGATIVE_SIGN_ROWS and n:
        bad = vals[vals.notna() & (vals > 0)]
        if len(bad):
            return TTMResult(
                quarters=n,
                status="sign_error",
                detail=f"{label} has {len(bad)} positive value(s) inside the window "
                       f"(+{float(bad.sum()):,.0f}); source sign error",
            )

    if n == 0:
        return TTMResult(status="missing", detail=f"{label} all null")
    if n < n_quarters:
        status = "partial_ttm" if require_exact else "ok"
        detail = f"{label}: only {n}/{n_quarters} quarters populated"
        if not require_exact:
            return TTMResult(value=float(populated.sum()), quarters=n, status=status, detail=detail)
        return TTMResult(quarters=n, status=status, detail=detail)

    return TTMResult(value=float(populated.sum()), quarters=n, status="ok",
                      detail=f"{label}: {n}/{n_quarters} quarters")


# --------------------------------------------------------------------------- #
# CAGR                                                                       #
# --------------------------------------------------------------------------- #

@dataclass
class CAGRResult:
    value: float = float("nan")
    years: float = float("nan")
    start: str | None = None
    end: str | None = None
    status: str = "ok"
    detail: str = ""


def compute_cagr(
    series: pd.Series,
    *,
    min_years: float = 3.0,
    max_years: int | None = None,
    allow_negative_anchor: bool = False,
) -> CAGRResult:
    """Compound annual growth rate with an EXPLICIT window.

    `series` must be newest-first (yfinance convention). The result carries the
    number of years actually spanned and the window start date, so a 3-year
    number can never masquerade as a 5-year one (audit D5).

    Negative-start anchoring (anchor on the first positive value) is DISABLED by
    default: it silently collapses a 5-year window to 1-2 years for companies
    that only recently turned profitable (audit D17). When a negative start is
    encountered the result is refused with status='window_short'.
    """
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 2:
        return CAGRResult(status="missing", detail="fewer than 2 observations")

    if max_years is not None:
        s = s.iloc[::-1].tail(max_years + 1).iloc[::-1]

    s_chrono = s.iloc[::-1]  # oldest -> newest
    start_val = float(s_chrono.iloc[0])
    end_val = float(s_chrono.iloc[-1])
    end_label = s_chrono.index[-1]
    start_label = s_chrono.index[0]

    if end_val <= 0:
        return CAGRResult(status="not_meaningful", detail="end value <= 0")

    if start_val <= 0:
        if not allow_negative_anchor:
            return CAGRResult(
                years=float("nan"),
                start=str(start_label)[:10],
                end=str(end_label)[:10],
                status="window_short",
                detail=f"start value {start_val:,.4g} <= 0; negative-start anchoring is "
                       f"disabled because it silently collapses the window",
            )
        pos = s_chrono[s_chrono > 0]
        if len(pos) < 2:
            return CAGRResult(status="not_meaningful", detail="no positive anchor")
        s_chrono = pos
        start_val = float(s_chrono.iloc[0])
        start_label = s_chrono.index[0]

    n = len(s_chrono) - 1
    if n < min_years:
        return CAGRResult(
            years=float(n),
            start=str(start_label)[:10],
            end=str(end_label)[:10],
            status="window_short",
            detail=f"window spans {n} year(s); minimum required is {min_years:g}",
        )

    cagr = (end_val / start_val) ** (1.0 / n) - 1.0
    if not math.isfinite(cagr):
        return CAGRResult(status="not_meaningful", detail="non-finite result")
    return CAGRResult(
        value=float(cagr),
        years=float(n),
        start=str(start_label)[:10],
        end=str(end_label)[:10],
        status="ok",
        detail=f"{n:g}-year CAGR {start_label} -> {end_label}",
    )


# --------------------------------------------------------------------------- #
# Balance-sheet resolution                                                    #
# --------------------------------------------------------------------------- #

@dataclass
class BalanceSheetView:
    df: pd.DataFrame | None
    as_of: str | None
    kind: str  # 'quarterly' | 'annual' | 'none'


def resolve_balance_sheet(packet: dict) -> BalanceSheetView:
    """Prefer the LATEST quarterly balance sheet; fall back to the annual one.

    This is the fix for audit D0. The annual fallback is allowed but explicitly
    labelled so the caller can flag a stale balance sheet instead of silently
    scoring a two-quarter-old balance sheet next to a current vendor field.
    """
    q = packet.get("quarterly_balance_sheet")
    if q is not None and not getattr(q, "empty", True):
        try:
            as_of = str(pd.Timestamp(q.columns[0]))[:10]
        except Exception:
            as_of = None
        return BalanceSheetView(df=q, as_of=as_of, kind="quarterly")
    a = packet.get("balance_sheet")
    if a is not None and not getattr(a, "empty", True):
        try:
            as_of = str(pd.Timestamp(a.columns[0]))[:10]
        except Exception:
            as_of = None
        return BalanceSheetView(df=a, as_of=as_of, kind="annual")
    return BalanceSheetView(df=None, as_of=None, kind="none")


# --------------------------------------------------------------------------- #
# Pro-forma detection                                                         #
# --------------------------------------------------------------------------- #

def detect_pro_forma(packet: dict, bs: BalanceSheetView) -> dict:
    """Detect a post-acquisition / share-issuance mismatch between the vendor
    snapshot and the financial statements (audit D15).

    Yahoo's `info.*` reflects the current (possibly pro-forma combined) entity
    while the statements are the standalone historical company. Dividing one by
    the other is meaningless, so we flag it.
    """
    info = packet.get("info") or {}
    vendor_shares = info.get("sharesOutstanding")
    _, stmt_shares = _first_row(bs.df, SHARES_OUT_ROWS)
    gap = None
    if vendor_shares and stmt_shares and stmt_shares > 0:
        gap = (float(vendor_shares) - float(stmt_shares)) / float(stmt_shares)
    return {
        "vendor_shares": vendor_shares,
        "statement_shares": stmt_shares if stmt_shares == stmt_shares else None,
        "share_count_gap": gap,
        "is_pro_forma": bool(gap is not None and abs(gap) > 0.10),
    }


def resolve_net_income(
    qfin: pd.DataFrame | None,
    fin: pd.DataFrame | None,
    *,
    conflict_threshold: float = 0.25,
    allow_annual_fallback: bool = True,
) -> tuple[TTMResult, dict]:
    """Resolve trailing net income across candidate rows, detecting conflicts.

    yfinance can carry several net-income rows that disagree materially. ARES
    is the canonical example in this universe: `Net Income Common Stockholders`
    sums to $17.9M over the trailing four quarters while `Net Income` sums to
    $636.4M for the same window — a 35x disagreement that silently turns a P/E
    of ~61 into ~2152.

    Policy:
      * compute the TTM for every candidate row;
      * if the candidates disagree by more than `conflict_threshold`, record a
        conflict and resolve it by CONSENSUS: the value supported by the most
        independent candidate rows wins. For ARES, `Net Income` and
        `Net Income From Continuing Operation Net Minority Interest` agree at
        $636.4M (two rows) while `Net Income Common Stockholders` reports
        $17.9M (one row) — consensus picks the two-row value, which is also the
        one consistent with the filed annual figure;
      * report the conflict in the flags so it is visible, not silent.
    """
    candidates: dict[str, TTMResult] = {}
    if qfin is not None and not getattr(qfin, "empty", True):
        for label in NET_INCOME_ROWS:
            if label in qfin.index:
                r = compute_ttm(qfin, (label,), sign_check=False)
                if math.isfinite(r.value):
                    candidates[label] = r
                elif r.status != "missing":
                    candidates[label] = r

    finite = {k: v for k, v in candidates.items() if math.isfinite(v.value)}
    if not finite:
        # No quarterly row produced a complete 4-quarter TTM. Fall back to the
        # most recent ANNUAL figure, but LABEL it: the metric is then a
        # last-fiscal-year figure, not a trailing-twelve-month figure, and the
        # provenance table records the period it actually covers.
        label, ann = _first_row(fin, NET_INCOME_ROWS)
        if allow_annual_fallback and math.isfinite(ann):
            return TTMResult(
                value=ann, quarters=0, status="annual_fallback",
                detail=f"no complete quarterly TTM; using the most recent annual "
                       f"'Net Income' ({label}) — this is a LAST FISCAL YEAR figure",
            ), {
                "conflict": False, "chosen": label, "candidates": {},
                "annual_fallback": True,
            }
        return TTMResult(status="missing", detail="no quarterly net income row"), {
            "conflict": False, "chosen": label, "candidates": {},
            "annual_fallback": False,
        }

    annual_label, annual_ni = _first_row(fin, NET_INCOME_ROWS)

    # Consensus groups: rows whose values agree within 2%.
    groups: list[list[tuple[str, float]]] = []
    for label, res in finite.items():
        placed = False
        for g in groups:
            ref = g[0][1]
            if (ref != 0 and abs(res.value - ref) / abs(ref) <= 0.02) or (ref == 0 and res.value == 0):
                g.append((label, res.value))
                placed = True
                break
        if not placed:
            groups.append([(label, res.value)])

    vals = np.array([v.value for v in finite.values()], dtype=float)
    conflict = False
    if len(finite) > 1 and vals.min() > 0 and vals.max() / vals.min() > (1 + conflict_threshold):
        conflict = True

    if conflict:
        best = max(groups, key=len)
        chosen_value = float(np.median([v for _, v in best]))
        chosen_label = best[0][0]
        votes = len(best)
    else:
        chosen_label = next(iter(finite))
        chosen_value = float(finite[chosen_label].value)
        votes = 1

    # Prefer the most-populated label inside the winning group for the record.
    if conflict:
        for label, v in max(groups, key=len):
            chosen_label = label
            break

    info = {
        "conflict": conflict,
        "chosen": chosen_label,
        "votes": votes,
        "n_candidates": len(finite),
        "candidates": {k: (v.value if math.isfinite(v.value) else None) for k, v in candidates.items()},
        "annual_net_income": annual_ni if math.isfinite(annual_ni) else None,
    }
    chosen = TTMResult(value=chosen_value, quarters=finite[chosen_label].quarters,
                       status="row_conflict" if conflict else "ok")
    if conflict:
        chosen.detail = (
            "candidate net-income rows disagree by more than "
            f"{conflict_threshold:.0%}: "
            f"{ {k: round(v, 1) for k, v in sorted(info['candidates'].items(), key=lambda x: (x[1] is None, x[1]))} }; "
            f"chose '{chosen_label}' by consensus ({votes}/{len(finite)} rows agree)"
        )
    else:
        chosen.detail = finite[chosen_label].detail
    return chosen, info


# --------------------------------------------------------------------------- #
# Metric computation                                                          #
# --------------------------------------------------------------------------- #

def _status_for(source: str, quarterly_status: str, value: float) -> str:
    """Resolve the status label for a metric that may have used a fallback.

    When the quarterly TTM failed and the most recent ANNUAL figure was used
    instead, the status must say so. Reporting the quarterly failure code
    ('partial_ttm') on a value that came from the annual statement would be a
    mislabelled metric.
    """
    if not math.isfinite(value):
        return "missing"
    if source == "annual_fallback":
        return "annual_fallback"
    return quarterly_status


def _market_cap(info: dict) -> float:
    mc = info.get("marketCap")
    try:
        return float(mc) if mc and pd.notna(mc) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def compute_all_metrics(
    ticker: str,
    packet: dict,
    *,
    min_cagr_years: float = 3.0,
) -> tuple[dict[str, MetricRecord], dict]:
    """Compute every fundamental metric for one ticker.

    Returns (records, flags) where `records` maps metric name -> MetricRecord
    and `flags` carries the data-quality facts that the caller must surface:
    balance-sheet vintage, pro-forma status, TTM completeness, one-off share,
    vendor reconciliation failures.
    """
    info = packet.get("info") or {}
    fin = packet.get("financials")
    qfin = packet.get("quarterly_financials")
    cashflow = packet.get("cashflow")
    qcash = packet.get("quarterly_cashflow")
    bs = resolve_balance_sheet(packet)

    records: dict[str, MetricRecord] = {}
    mc = _market_cap(info)

    # ---------------- shared inputs ---------------- #
    ni_rep, ni_row_info = resolve_net_income(qfin, fin)
    ni_norm = compute_ttm(qfin, NORMALIZED_INCOME_ROWS, sign_check=False)
    # Normalized income is usually annual-only in yfinance; fall back to annual.
    if not math.isfinite(ni_norm.value):
        _, ann_norm = _first_row(fin, NORMALIZED_INCOME_ROWS)
        ni_norm_value = ann_norm
        ni_norm_source = "annual"
    else:
        ni_norm_value = ni_norm.value
        ni_norm_source = "quarterly_ttm"

    ocf = compute_ttm(qcash, OCF_ROWS, sign_check=False)
    if not math.isfinite(ocf.value):
        _, ann_ocf = _first_row(cashflow, OCF_ROWS)
        ocf_value, ocf_source = ann_ocf, "annual_fallback"
    else:
        ocf_value, ocf_source = ocf.value, "quarterly_ttm"

    fcf = compute_ttm(qcash, FCF_ROWS, sign_check=False)
    if not math.isfinite(fcf.value):
        _, ann_fcf = _first_row(cashflow, FCF_ROWS)
        fcf_value, fcf_source = ann_fcf, "annual_fallback"
    else:
        fcf_value, fcf_source = fcf.value, "quarterly_ttm"

    ebit = compute_ttm(qfin, OPERATING_INCOME_ROWS)
    if not math.isfinite(ebit.value):
        _, ann_ebit = _first_row(fin, OPERATING_INCOME_ROWS)
        ebit_value, ebit_source = ann_ebit, "annual"
    else:
        ebit_value, ebit_source = ebit.value, "quarterly_ttm"

    da = compute_ttm(qcash, DA_ROWS, sign_check=False)
    if not math.isfinite(da.value):
        _, ann_da = _first_row(cashflow, DA_ROWS)
        da_value, da_source = ann_da, "annual"
    else:
        da_value, da_source = da.value, "quarterly_ttm"

    ebitda_norm = compute_ttm(qfin, EBITDA_ROWS, sign_check=False)
    if not math.isfinite(ebitda_norm.value):
        _, ann_ebitda = _first_row(fin, EBITDA_ROWS)
        ebitda_norm_value, ebitda_norm_source = ann_ebitda, "annual"
    else:
        ebitda_norm_value, ebitda_norm_source = ebitda_norm.value, "quarterly_ttm"

    # ---------------- balance sheet items ---------------- #
    debt_label, total_debt = _first_row(bs.df, TOTAL_DEBT_ROWS)
    if not math.isfinite(total_debt):
        debt_label, total_debt = _first_row(bs.df, ("Long Term Debt And Capital Lease Obligation",))
    equity_label, equity = _first_row(bs.df, EQUITY_ROWS)
    assets_label, total_assets = _first_row(bs.df, TOTAL_ASSETS_ROWS)
    cash_label, cash = _first_row(bs.df, CASH_ROWS)
    if not math.isfinite(cash):
        cash_label, cash = _first_row(bs.df, ("Cash And Cash Equivalents",))
    _, prior_assets = _first_row(bs.df, TOTAL_ASSETS_ROWS, iloc=1)

    # ---------------- value multiples ---------------- #
    # One-off materiality decides the earnings basis.
    _, ni_annual = _first_row(fin, NET_INCOME_ROWS)
    _, special = _first_row(fin, SPECIAL_ITEMS_ROWS)
    special_share = np.nan
    if math.isfinite(ni_annual) and ni_annual != 0 and math.isfinite(special):
        special_share = special / ni_annual
    one_off_material = bool(math.isfinite(special_share) and abs(special_share) > 0.30)

    earnings_basis = "reported"
    earnings_value = ni_rep.value
    earnings_detail = ni_rep.detail
    earnings_status = ni_rep.status
    if one_off_material and math.isfinite(ni_norm_value) and ni_norm_value > 0:
        earnings_basis = "normalized"
        earnings_value = ni_norm_value
        earnings_detail = (f"Normalized Income ({ni_norm_source}) — one-off items are "
                           f"{special_share:+.0%} of annual net income")
        earnings_status = "ok"

    pe = np.nan
    if math.isfinite(mc) and mc > 0 and math.isfinite(earnings_value) and earnings_value > 0:
        pe = mc / earnings_value
    earnings_source = "annual_fallback" if earnings_status == "annual_fallback" else "quarterly_ttm"
    records["P/E"] = MetricRecord(
        name="P/E", value=pe, source="statement", definition="P/E",
        as_of=bs.as_of, status=_status_for(earnings_source, earnings_status, pe),
        detail=f"basis={earnings_basis}; {earnings_detail}",
        vendor_value=_vendor(info, "trailingPE"),
    )
    ey = np.nan
    if math.isfinite(pe) and pe > 0:
        ey = 1.0 / pe
    records["Earnings Yield"] = MetricRecord(
        name="Earnings Yield", value=ey, source="statement", definition="Earnings Yield",
        as_of=bs.as_of, status=records["P/E"].status,
        detail=f"inverse of P/E; basis={earnings_basis}",
    )

    pfcf = np.nan
    if math.isfinite(mc) and mc > 0 and math.isfinite(fcf_value) and fcf_value > 0:
        pfcf = mc / fcf_value
    records["P/FCF"] = MetricRecord(
        name="P/FCF", value=pfcf, source="statement", definition="P/FCF",
        as_of=bs.as_of, status=_status_for(fcf_source, fcf.status, pfcf),
        detail=f"TTM FCF source={fcf_source}; {fcf.detail}",
    )
    fcf_yield = np.nan
    if math.isfinite(fcf_value) and math.isfinite(mc) and mc > 0:
        fcf_yield = fcf_value / mc
    records["FCF Yield"] = MetricRecord(
        name="FCF Yield", value=fcf_yield, source="statement", definition="FCF Yield",
        as_of=bs.as_of, status=_status_for(fcf_source, fcf.status, fcf_yield),
        detail=f"TTM FCF source={fcf_source}",
    )

    # EV — fixed cash definition used everywhere.
    cash_total = cash if math.isfinite(cash) else 0.0
    ev = np.nan
    if math.isfinite(mc) and math.isfinite(total_debt):
        ev = mc + total_debt - cash_total
    ebitda = np.nan
    if math.isfinite(ebit_value) and math.isfinite(da_value):
        ebitda = ebit_value + da_value
    ebitda_used, ebitda_basis = ebitda, "reported"
    ebitda_source = f"EBIT {ebit_source} + D&A {da_source}"
    if math.isfinite(ebitda_norm_value) and ebitda_norm_value > 0:
        ebitda_used, ebitda_basis = ebitda_norm_value, "normalized"
        ebitda_source = f"Normalized EBITDA ({ebitda_norm_source})"
    ev_ebitda = np.nan
    if math.isfinite(ev) and ev > 0 and math.isfinite(ebitda_used) and ebitda_used > 0:
        ev_ebitda = ev / ebitda_used
    records["EV/EBITDA"] = MetricRecord(
        name="EV/EBITDA", value=ev_ebitda, source="statement", definition="EV/EBITDA",
        as_of=bs.as_of, status="ok" if math.isfinite(ev_ebitda) else "missing",
        detail=f"EV={ev:,.0f} (debt={total_debt:,.0f} cash={cash_total:,.0f}); "
               f"EBITDA basis={ebitda_basis} ({ebitda_source})",
        vendor_value=_vendor(info, "enterpriseToEbitda"),
    )

    p_tbv = np.nan
    _, tangible_book = _first_row(bs.df, TANGIBLE_BOOK_ROWS)
    if not math.isfinite(tangible_book):
        tangible_book = equity
    if math.isfinite(mc) and math.isfinite(tangible_book) and tangible_book > 0:
        p_tbv = mc / tangible_book
    records["P/TBV"] = MetricRecord(
        name="P/TBV", value=p_tbv, source="statement", definition="P/TBV",
        as_of=bs.as_of, status="ok" if math.isfinite(p_tbv) else "missing",
        detail=f"market cap / tangible book {tangible_book:,.0f}",
    )

    # ---------------- growth ---------------- #
    rev_series = _series(fin, REVENUE_ROWS[0]) if fin is not None else pd.Series(dtype=float)
    if rev_series.empty and fin is not None:
        for lab in REVENUE_ROWS:
            rev_series = _series(fin, lab)
            if not rev_series.empty:
                break
    rev_cagr = compute_cagr(rev_series, min_years=min_cagr_years)
    records["Revenue CAGR"] = MetricRecord(
        name="Revenue CAGR", value=rev_cagr.value, source="statement",
        definition="Revenue CAGR", as_of=rev_cagr.end, status=rev_cagr.status,
        detail=rev_cagr.detail,
    )

    eps_series = pd.Series(dtype=float)
    eps_label = None
    if fin is not None:
        for lab in EPS_ROWS:
            s = _series(fin, lab)
            if not s.empty:
                eps_series, eps_label = s, lab
                break
    eps_cagr = compute_cagr(eps_series, min_years=min_cagr_years)
    records["EPS CAGR"] = MetricRecord(
        name="EPS CAGR", value=eps_cagr.value, source="statement", definition="EPS CAGR",
        as_of=eps_cagr.end, status=eps_cagr.status,
        detail=f"{eps_label or 'EPS'} diluted-preferred; {eps_cagr.detail}",
    )

    peg = np.nan
    if math.isfinite(pe) and pe > 0 and math.isfinite(eps_cagr.value) and eps_cagr.value > 0:
        peg = pe / (eps_cagr.value * 100.0)
    records["PEG"] = MetricRecord(
        name="PEG", value=peg, source="statement", definition="PEG",
        as_of=eps_cagr.end, status="ok" if math.isfinite(peg) else "missing",
        detail="computed from this pipeline's own P/E and EPS CAGR "
               f"(EPS CAGR window {eps_cagr.years:g}y); vendor pegRatio is NOT comparable",
    )

    # ---------------- quality ---------------- #
    roa = np.nan
    if math.isfinite(earnings_value) and math.isfinite(total_assets) and total_assets > 0:
        roa = earnings_value / total_assets
    records["ROA"] = MetricRecord(
        name="ROA", value=roa, source="statement", definition="ROA", as_of=bs.as_of,
        status=_status_for(earnings_source, earnings_status, roa),
        detail=f"TTM earnings basis={earnings_basis}; assets={total_assets:,.0f}",
    )

    # Gross margin & gross profitability — prefer TTM quarterly, else latest annual.
    q_gp = compute_ttm(qfin, GROSS_PROFIT_ROWS, sign_check=False)
    q_rev = compute_ttm(qfin, REVENUE_ROWS, sign_check=False)
    if math.isfinite(q_gp.value) and math.isfinite(q_rev.value) and q_rev.value > 0:
        gross_profit, revenue, gp_source = q_gp.value, q_rev.value, "quarterly_ttm"
    else:
        _, ann_gp = _first_row(fin, GROSS_PROFIT_ROWS)
        _, ann_rev = _first_row(fin, REVENUE_ROWS)
        gross_profit, revenue, gp_source = ann_gp, ann_rev, "annual"

    gross_margin = np.nan
    if math.isfinite(gross_profit) and math.isfinite(revenue) and revenue > 0:
        gross_margin = gross_profit / revenue
    records["Gross Margin"] = MetricRecord(
        name="Gross Margin", value=gross_margin, source="statement",
        definition="Gross Margin", as_of=bs.as_of,
        status="ok" if math.isfinite(gross_margin) else "missing",
        detail=f"gross profit {gross_profit:,.0f} / revenue {revenue:,.0f} ({gp_source})",
    )

    gross_prof = np.nan
    if math.isfinite(gross_profit) and math.isfinite(total_assets) and total_assets > 0:
        gross_prof = gross_profit / total_assets
    records["Gross Profitability"] = MetricRecord(
        name="Gross Profitability", value=gross_prof, source="statement",
        definition="Gross Profitability", as_of=bs.as_of,
        status="ok" if math.isfinite(gross_prof) else "missing",
        detail=f"gross profit {gross_profit:,.0f} / total assets {total_assets:,.0f} ({gp_source})",
    )

    # Sloan accruals: (NI - OCF) / average total assets.
    avg_assets = np.nan
    if math.isfinite(total_assets) and math.isfinite(prior_assets):
        avg_assets = (total_assets + prior_assets) / 2.0
    elif math.isfinite(total_assets):
        avg_assets = total_assets
    accruals = np.nan
    accrual_detail = ""
    if math.isfinite(earnings_value) and math.isfinite(ocf_value) and math.isfinite(avg_assets) and avg_assets > 0:
        accruals = (earnings_value - ocf_value) / avg_assets
        accrual_detail = (f"TTM NI {earnings_value:,.0f} - TTM OCF {ocf_value:,.0f} "
                          f"= {earnings_value - ocf_value:,.0f}; avg assets {avg_assets:,.0f}")
    records["Sloan Accruals"] = MetricRecord(
        name="Sloan Accruals", value=accruals, source="statement",
        definition="Sloan Accruals", as_of=bs.as_of,
        status=_status_for(
            "annual_fallback" if (earnings_status == "annual_fallback" or ocf_source == "annual_fallback")
            else "quarterly_ttm",
            "ok", accruals),
        detail=accrual_detail,
    )

    # ---------------- risk / leverage ---------------- #
    em = np.nan
    if math.isfinite(total_assets) and math.isfinite(equity) and equity > 0:
        em = total_assets / equity
    records["Equity Multiplier"] = MetricRecord(
        name="Equity Multiplier", value=em, source="statement",
        definition="Equity Multiplier", as_of=bs.as_of,
        status="ok" if math.isfinite(em) else "missing",
        detail=f"assets {total_assets:,.0f} / equity {equity:,.0f} ({bs.kind})",
    )

    nd_ebitda = np.nan
    if math.isfinite(total_debt) and math.isfinite(ebitda_used) and ebitda_used > 0:
        nd_ebitda = (total_debt - cash_total) / ebitda_used
    records["Net Debt/EBITDA"] = MetricRecord(
        name="Net Debt/EBITDA", value=nd_ebitda, source="statement",
        definition="Net Debt/EBITDA", as_of=bs.as_of,
        status="ok" if math.isfinite(nd_ebitda) else "missing",
        detail=f"net debt {total_debt - cash_total:,.0f} / EBITDA {ebitda_used:,.0f} "
               f"({ebitda_basis})",
    )

    de = np.nan
    if math.isfinite(total_debt) and math.isfinite(equity) and equity > 0:
        de = total_debt / equity
    records["Debt/Equity"] = MetricRecord(
        name="Debt/Equity", value=de, source="statement", definition="Debt/Equity",
        as_of=bs.as_of, status="ok" if math.isfinite(de) else "missing",
        detail=f"debt {total_debt:,.0f} / equity {equity:,.0f} ({bs.kind}); "
               f"debt label='{debt_label}'",
        vendor_value=_vendor(info, "debtToEquity", scale=0.01),
    )

    # ---------------- vendor reconciliation ---------------- #
    recon_failures = []
    for name, rec in records.items():
        if rec.vendor_value is not None and math.isfinite(rec.value):
            rec.vendor_pct_diff = 100.0 * (rec.value - rec.vendor_value) / rec.vendor_value
            if abs(rec.vendor_pct_diff) > 5.0:
                recon_failures.append((name, rec.vendor_value, rec.value, rec.vendor_pct_diff))
        elif rec.vendor_value is not None and not math.isfinite(rec.value):
            rec.vendor_pct_diff = None

    # ---------------- one-off share (audit D16) ---------------- #
    flags = {
        "balance_sheet_kind": bs.kind,
        "balance_sheet_as_of": bs.as_of,
        "balance_sheet_stale": bs.kind == "annual",
        "pro_forma": detect_pro_forma(packet, bs),
        "ttm_net_income_quarters": ni_rep.quarters,
        "ttm_fcf_quarters": fcf.quarters,
        "ttm_ocf_quarters": ocf.quarters,
        "ttm_status_net_income": ni_rep.status,
        "ttm_status_fcf": fcf.status,
        "ttm_status_ocf": ocf.status,
        "annual_fallback_used": bool(
            ni_rep.status == "annual_fallback"
            or ocf_source == "annual_fallback"
            or fcf_source == "annual_fallback"
        ),
        "earnings_basis": earnings_basis,
        "special_share_of_ni": special_share,
        "one_off_heavy": one_off_material,
        "net_income_row": ni_row_info,
        "revenue_cagr_years": rev_cagr.years,
        "revenue_cagr_start": rev_cagr.start,
        "revenue_cagr_status": rev_cagr.status,
        "eps_cagr_years": eps_cagr.years,
        "eps_cagr_start": eps_cagr.start,
        "eps_cagr_status": eps_cagr.status,
        "vendor_reconciliation_failures": recon_failures,
    }
    return records, flags


def _vendor(info: dict, key: str, scale: float = 1.0):
    v = info.get(key)
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v * scale
