"""Research report (HTML + Markdown) assembled from whatever stage outputs exist."""
from __future__ import annotations

import html
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_mc.reporting import figures as F

CSS = """
:root{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#8a8984;--rule:#e4e3df;--warn:#fff4d6;--warnb:#c98500}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#1a1a19;--ink:#fff;--ink2:#c3c2b7;--muted:#9a9990;--rule:#383835;--warn:#3a3020;--warnb:#c98500}}
:root[data-theme="dark"]{--bg:#1a1a19;--ink:#fff;--ink2:#c3c2b7;--muted:#9a9990;--rule:#383835;--warn:#3a3020;--warnb:#c98500}
body{background:var(--bg);color:var(--ink);font:14px/1.55 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1100px;margin:0 auto;padding:16px}
h1{font-size:24px}h2{font-size:19px;border-bottom:1px solid var(--rule);padding-bottom:4px;margin-top:36px}
h3{font-size:15px}table{border-collapse:collapse;font-size:12px;margin:8px 0;display:block;overflow-x:auto}
th,td{border-bottom:1px solid var(--rule);padding:3px 8px;text-align:right;white-space:nowrap}th{color:var(--ink2)}
td:first-child,th:first-child{text-align:left}.banner{background:var(--warn);border-left:4px solid var(--warnb);padding:10px 14px;margin:12px 0}
.hero{display:flex;gap:28px;flex-wrap:wrap;margin:12px 0}.hero div{min-width:150px}.hero b{display:block;font-size:26px}
.hero span{color:var(--ink2);font-size:12px}figure{margin:14px 0}img{max-width:100%;background:#fcfcfb}
figcaption{color:var(--ink2);font-size:12px}.note{color:var(--ink2);font-size:12.5px}code{font-size:12px}
"""


def _tbl(df: pd.DataFrame, pct=(), money=(), dec=3, index=False):
    d = df.copy()
    for c in d.columns:
        if c in pct:
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.1%}")
        elif c in money:
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"${v:,.0f}")
        elif pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{dec}f}")
    return d.to_html(index=index, border=0, escape=True)


def _fig(name, cap):
    return f'<figure><img src="figures/{html.escape(name)}" alt="{html.escape(cap)}"><figcaption>{html.escape(cap)}</figcaption></figure>'


def _load(p: Path, kind="csv"):
    if not p.exists():
        return None
    if kind == "csv":
        return pd.read_csv(p)
    if kind == "pkl":
        with open(p, "rb") as f:
            return pickle.load(f)
    return json.loads(p.read_text())


def build_report(ctx, fitted: dict) -> Path:
    c = ctx.cfg
    out = ctx.out
    from portfolio_mc.provenance import verify_stage
    verify_stage(ctx,"compare")
    for stage,marker in [("backtest","backtest_summary.csv"),("uncertainty","uncertainty_summary.csv"),("sensitivity","sensitivity_expected_returns.csv"),("diagnostics","history_vs_sim.pkl")]:
        if (out/marker).exists():verify_stage(ctx,stage)
    info = _load(out / "run_info.json", "json")
    summ = _load(out / "compare_summary.csv")
    results = _load(out / "compare_results.pkl", "pkl")
    unc = _load(out / "uncertainty_summary.csv")
    bt_s = _load(out / "backtest_summary.csv")
    bt_r = _load(out / "backtest_records.csv")
    bt_p = _load(out / "backtest_parameters.csv")
    sens = {k: _load(out / f"sensitivity_{k}.csv") for k in
            ("expected_returns", "nu", "estimation_window", "crisis", "truncation", "block_length", "rebalancing", "reconciliation")}
    diag = _load(out / "history_vs_sim.pkl", "pkl")
    fitdiag = _load(out / "fit_diagnostics.json", "json")
    if summ is None or results is None:
        raise FileNotFoundError("run `compare` before `report`")
    if "finite_mean_headline_eligible" not in summ.columns:
        raise ValueError("comparison lacks a finite-mean contract audit; rerun compare before headline reporting")
    admissible = set(summ.loc[summ.finite_mean_headline_eligible.astype(bool), "model"])
    if not admissible:
        raise ValueError("no finite-arithmetic-mean headline models: use arithmetic reconciliation and verified model families; lognormal-equivalent targets are not common arithmetic means")
    excluded = summ[~summ.model.isin(admissible)].copy()
    if len(excluded):excluded.to_csv(out / "excluded_from_headlines.csv", index=False)
    summ = summ[summ.model.isin(admissible)].copy()
    results = {key:value for key,value in results.items() if key[2] in admissible}
    if unc is not None:unc = unc[unc.model.isin(admissible)].copy()
    for key,value in sens.items():
        if value is not None and "model" in value.columns:sens[key] = value[value.model.isin(admissible)].copy()
    models = list(dict.fromkeys(summ.model))
    synth = c.run.synthetic_data
    policy = c.accounting.primary_policy
    s = c.simulation
    foot = (f"{'SYNTHETIC DATA. ' if synth else ''}Assumptions: V0 ${s.initial_wealth:,.0f}, contributions "
            f"{[(x['month'], x['amount']) for x in s.contributions]}, target ${s.target_wealth:,.0f}, "
            f"{s.horizon_months} months, nominal USD, costs {c.accounting.transaction_cost_bps:g} bp, fee "
            f"{c.accounting.annual_fee:.2%}, cash {c.portfolio.cash_annual_return:.1%}. Simulated, not predicted.")
    fw = F.FigureWriter(out / "figures", models, synth, c.report.figure_dpi, foot, s.horizon_months)
    contributed = info["total_contributed"]
    for mode in s.comparison_modes:
        F.terminal_wealth(fw, results, mode, policy, s.target_wealth, contributed)
        F.fan_charts(fw, results, mode, policy, s.target_wealth, [x["month"] for x in s.contributions])
    F.target_probabilities(fw, summ, policy, unc)
    prim_key = ("common_expected_returns", policy, c.primary_model)
    if prim_key in results:
        F.example_paths(fw, results[prim_key], s.target_wealth)
    F.drawdowns(fw, results, "common_expected_returns", policy)
    if diag is not None:
        F.return_distribution(fw, diag)
        F.vol_clustering(fw, diag)
        F.correlation_behaviour(fw, diag)
    prim = fitted.get(c.primary_model)
    if prim is not None and hasattr(prim, "gamma"):
        F.regime_panels(fw, prim, ctx.data.factor_monthly)
    if sens["expected_returns"] is not None:
        F.line_sensitivity(fw, sens["expected_returns"], "shift_annual", "sensitivity_expected_returns",
                           "Sensitivity to long-run expected returns (all assets shifted)",
                           "ASSUMED shift of every annual expected return", xfmt="pct")
    if sens["nu"] is not None:
        F.line_sensitivity(fw, sens["nu"], "nu", "sensitivity_nu", "Sensitivity to Student-t degrees of freedom",
                           "ASSUMED nu (regime covariances held fixed)", by="__none__")
    if sens["estimation_window"] is not None and "p_target" in sens["estimation_window"]:
        F.line_sensitivity(fw, sens["estimation_window"], "window_years", "sensitivity_window",
                           "Sensitivity to the estimation window (primary model refitted)", "years of history used",
                           by="__none__")
    if sens["crisis"] is not None:
        F.crisis_heatmap(fw, sens["crisis"])
    if sens["truncation"] is not None:
        F.line_sensitivity(fw, sens["truncation"], "max_shock_sd", "sensitivity_truncation",
                           "Sensitivity to the tail truncation radius", "max shock (standard deviations)", by="__none__")
    if sens["block_length"] is not None:
        F.line_sensitivity(fw, sens["block_length"], "mean_block_months", "sensitivity_block_length",
                           "Block bootstrap: sensitivity to mean block length", "mean block length (months)",
                           by="__none__")
    if bt_s is not None and bt_r is not None:
        F.backtest_panels(fw, bt_s, bt_r)
    if bt_p is not None:
        F.parameter_stability(fw, bt_p, c.primary_model)
    figs = dict(fw.files)

    A = summ[(summ["mode"] == "common_expected_returns") & (summ.policy == policy)].set_index("model")
    B = summ[(summ["mode"] == "model_own_drift") & (summ.policy == policy)].set_index("model")
    pm = A.loc[c.primary_model] if c.primary_model in A.index else None
    H = []
    title = "Portfolio Monte Carlo: research report"
    H.append(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>Portfolio Monte Carlo Report</title><style>{CSS}</style></head><body><h1>{title}</h1>")
    if synth:
        H.append("<div class='banner'><b>SYNTHETIC DATA.</b> Every number below comes from a simulated market "
                 "generated by the software for validation. Nothing here describes real markets or real performance.</div>")
    H.append(f"<p class='note'>Config <code>{html.escape(info['config'])}</code> · fingerprint {info['fingerprint']} · "
             f"as-of {info['asof_month']} · portfolio {html.escape(info['portfolio_source'])} · expected returns "
             f"{html.escape(info['expected_returns_source'])}</p>")
    if len(excluded):
        H.append("<div class='banner'>Excluded from arithmetic-mean headlines: " + html.escape(", ".join(sorted(set(excluded.model)))) + ". See excluded_from_headlines.csv for contract status.</div>")
    H.append("<div class='banner'>These are model-conditional simulations, not predictions. The Monte Carlo interval "
             "measures simulation noise only; parameter and model uncertainty are reported separately and are much larger.</div>")
    if pm is not None:
        H.append("<h2>Headline (primary model, Mode A: common expected returns)</h2><div class='hero'>")
        H.append(f"<div><b>{pm.p_target_at_horizon:.1%}</b><span>P(wealth ≥ ${s.target_wealth:,.0f} at month {s.horizon_months})<br>"
                 f"MC 95% CI {pm.mc_ci95_low:.1%}–{pm.mc_ci95_high:.1%}</span></div>")
        if unc is not None and c.primary_model in set(unc.model):
            u = unc.set_index("model").loc[c.primary_model]
            H.append(f"<div><b>{u.p_target_q05:.0%}–{u.p_target_q95:.0%}</b><span>5–95% range across parameter "
                     f"draws ({u.layers})<br>epistemic sd {u.epistemic_sd:.1%}</span></div>")
        H.append(f"<div><b>{A.p_target_at_horizon.min():.0%}–{A.p_target_at_horizon.max():.0%}</b><span>range across "
                 f"{len(A)} models (Mode A)</span></div>")
        H.append(f"<div><b>${pm.median_terminal:,.0f}</b><span>median terminal wealth</span></div>")
        H.append(f"<div><b>${pm.p5_terminal:,.0f}</b><span>5th percentile · ES5% ${pm.es5_terminal:,.0f}</span></div>")
        H.append(f"<div><b>{pm.p_below_contributed:.1%}</b><span>P(end below ${contributed:,.0f} contributed)</span></div>")
        H.append("</div>")
        H.append(f"<p class='note'>Reference: a constant {info['required_constant_annual_return_to_hit_target']:.2%}/yr "
                 f"compound return reaches the target exactly. The primary model's long-run portfolio expected "
                 f"return (Mode A) is {pm.stationary_expected_annual_return_portfolio:.2%}/yr arithmetic; over this "
                 f"horizon from today's state it is {pm.horizon_expected_annual_return:.2%}/yr. "
                 f"P(crossing the target at any month-end) = {pm.p_target_ever_crossed_monthly:.1%} (a different, "
                 f"larger quantity; monthly checks understate continuous crossing).</p>")
    H.append("<h2>1. Model comparison</h2>")
    H.append("<p class='note'><b>Mode A</b> gives every model the same long-run expected returns, so differences come "
             "from volatility, regimes, correlations and tails. <b>Mode B</b> lets each model use its own estimated drift - "
             "its target probabilities differ mainly because the expected returns differ (shown in the table).</p>")
    cols = ["p_target_at_horizon", "mc_ci95_low", "mc_ci95_high", "p_target_ever_crossed_monthly", "median_terminal",
            "mean_terminal", "p5_terminal", "p10_terminal", "p25_terminal", "p75_terminal", "p90_terminal", "p95_terminal",
            "p_below_contributed", "es5_terminal", "p50_max_drawdown", "p_drawdown_ge_30pct", "p_drawdown_ge_50pct",
            "p50_annualized_return", "stationary_expected_annual_return_portfolio",
            "stationary_lognormal_equiv_annual_return_portfolio", "horizon_expected_annual_return"]
    pct = [x for x in cols if x.startswith(("p_", "mc_", "stationary", "horizon", "p50_ann", "p50_max"))]
    money = [x for x in cols if x.endswith("terminal")]
    for name, d in (("Mode A: common expected returns", A), ("Mode B: each model's own drift", B)):
        if len(d):
            H.append(f"<h3>{name} ({policy} rebalancing)</h3>" + _tbl(d[cols].reset_index(), pct=pct, money=money))
    H.append("<p class='note'><code>stationary_expected_annual_return_portfolio</code> is E[gross]^12−1 implied by the "
             "model's stationary distribution after reconciliation; under lognormal-moment reconciliation it can exceed "
             "the target for fat-tailed models, and for GARCH-type models it is numerically unstable (their stationary "
             "E[exp(r)] is infinite in theory). <code>horizon_expected_annual_return</code> is the simulated mean monthly "
             f"return over {s.horizon_months} months from today's state.</p>")
    pol = summ[summ["mode"] == "common_expected_returns"].pivot(index="model", columns="policy", values="p_target_at_horizon")
    H.append("<h3>Buy-and-hold vs rebalancing (Mode A, P(target))</h3>" + _tbl(pol.reset_index(), pct=list(pol.columns)))
    for name in ["target_probability.png", "terminal_wealth_common_expected_returns.png", "terminal_wealth_model_own_drift.png",
                 "fan_charts_common_expected_returns.png", "example_paths.png", "max_drawdown.png"]:
        if name in figs:
            H.append(_fig(name, figs[name]))
    H.append("<h2>2. Parameter and model uncertainty</h2>")
    if unc is not None:
        H.append("<p class='note'>Outer loop over parameter draws. <code>inner_mc_sd</code> is Monte Carlo noise of each "
                 "inner run, removed in <code>epistemic_sd</code>. These ranges do not include the possibility that every "
                 "model family is wrong.</p>")
        H.append(_tbl(unc, pct=[x for x in unc.columns if x.startswith(("p_target", "total_sd", "inner", "epistemic", "portfolio_er"))],
                      money=["median_terminal_q05", "median_terminal_q95"]))
    else:
        H.append("<p>Not run (<code>uncertainty</code> command).</p>")
    H.append("<h2>3. Sensitivity analysis</h2>")
    for key, title_, pcols in (("expected_returns", "Expected-return assumptions", ["shift_annual"]),
                               ("nu", "Student-t degrees of freedom", []), ("estimation_window", "Estimation window", []),
                               ("crisis", "Crisis probability and persistence (ASSUMED scenarios)", ["stationary_stress_share"]),
                               ("truncation", "Tail truncation", []), ("block_length", "Bootstrap block length", []),
                               ("rebalancing", "Rebalancing policy", []), ("reconciliation", "Drift reconciliation method", [])):
        d = sens[key]
        if d is None:
            continue
        keep = [x for x in d.columns if not x.startswith("param_")]
        H.append(f"<h3>{title_}</h3>" + _tbl(d[keep], pct=pcols + [x for x in keep if x.startswith(("p_target", "mc_se", "p50_", "portfolio_expected"))],
                                            money=[x for x in keep if x.endswith("terminal")]))
        fname = {"expected_returns": "sensitivity_expected_returns.png", "nu": "sensitivity_nu.png",
                 "estimation_window": "sensitivity_window.png", "crisis": "sensitivity_crisis.png",
                 "truncation": "sensitivity_truncation.png", "block_length": "sensitivity_block_length.png"}.get(key)
        if fname in figs:
            H.append(_fig(fname, figs[fname]))
    H.append("<h2>4. Out-of-sample validation (walk-forward)</h2>")
    if bt_s is not None:
        H.append("<p class='note'>Rolling-origin forecasts using only data available at each origin. Lower CRPS is better; "
                 "VaR hit rates should be near 5%/1%; PIT should be uniform; coverage should match its level. "
                 "12-month windows overlap, so their tests are descriptive only. These checks support, but cannot prove, "
                 f"{s.horizon_months}-month accuracy.</p>")
        keep = [x for x in bt_s.columns if not x.endswith("expected_rate")]
        H.append(_tbl(bt_s[keep], dec=4))
        for k_, v_ in figs.items():
            if k_.startswith(("backtest_", "parameter_stability")):
                H.append(_fig(k_, v_))
        tinfo = _load(out / "backtest_targets.json", "json")
        if tinfo:
            H.append(f"<p class='note'>Backtest targets: {html.escape(json.dumps(tinfo))}</p>")
    else:
        H.append("<p>Not run (<code>backtest</code> command).</p>")
    H.append("<h2>5. Does each model reproduce history?</h2>")
    if diag is not None:
        H.append(_tbl(diag["table"].reset_index(), pct=["mean_annual", "vol_annual", "q01", "q05"]))
        for name in ("return_distribution.png", "volatility_clustering.png", "correlation_behaviour.png"):
            if name in figs:
                H.append(_fig(name, figs[name]))
    H.append("<h2>6. Primary model: regimes</h2>")
    for name in ("regime_transition.png", "regime_history.png"):
        if name in figs:
            H.append(_fig(name, figs[name]))
    if fitdiag:
        H.append("<h2>7. Fitted model diagnostics</h2>")
        for n, d in fitdiag.items():
            H.append(f"<h3>{html.escape(n)}</h3><pre style='white-space:pre-wrap;font-size:11.5px'>"
                     f"{html.escape(json.dumps(d, indent=1, default=str)[:6000])}</pre>")
    H.append("<h2>8. Data notes and limitations</h2><ul>")
    for n in info["data_notes"]:
        H.append(f"<li>{html.escape(n)}</li>")
    H.append("<li>See METHODOLOGY.md for each model's assumptions and failure modes.</li></ul></body></html>")
    path = out / "report.html"
    path.write_text("\n".join(H))
    md = [f"# {title}", "", "**SYNTHETIC DATA - not real results.**" if synth else "", ""]
    if pm is not None:
        md += [f"- P(target at month {s.horizon_months}), primary model, Mode A: **{pm.p_target_at_horizon:.2%}** "
               f"(MC 95% CI {pm.mc_ci95_low:.2%}-{pm.mc_ci95_high:.2%})",
               f"- Median terminal wealth: ${pm.median_terminal:,.0f}; 5th pct ${pm.p5_terminal:,.0f}",
               f"- Model range (Mode A): {A.p_target_at_horizon.min():.1%}-{A.p_target_at_horizon.max():.1%}", ""]
    md += ["## Model comparison (Mode A)", "", "```",
           A[["p_target_at_horizon", "mc_se", "median_terminal", "p5_terminal", "p50_max_drawdown"]].to_string(),
           "```", "", "Full report with figures: report.html"]
    (out / "report.md").write_text("\n".join(md))
    return path
