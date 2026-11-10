"""Plot historical observations, simulated results and validation diagnostics."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
ASSUME = "#8a8984"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "legend.frameon": False, "lines.linewidth": 2.0,
})

dollars = FuncFormatter(lambda v, _: f"${v / 1e6:.1f}M" if abs(v) >= 1e6 else f"${v / 1e3:.0f}k")


class FigureWriter:
    def __init__(self, out_dir: Path, models: list[str], synthetic: bool, dpi: int, footnote: str, horizon_months: int):
        self.horizon_months = horizon_months
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.color = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(models)}
        if len(models) > len(PALETTE):
            raise ValueError("more than 8 models: facet the figures instead of cycling colors")
        self.synthetic, self.dpi, self.footnote = synthetic, dpi, footnote
        self.files: list[tuple[str, str]] = []

    def save(self, fig, name: str, caption: str):
        if self.synthetic:
            fig.text(0.5, 0.5, "SYNTHETIC DATA", ha="center", va="center", fontsize=40, color="#000000",
                     alpha=0.06, rotation=25, transform=fig.transFigure, zorder=100)
        fig.text(0.01, 0.005, self.footnote, fontsize=6.5, color=MUTED, ha="left", va="bottom")
        path = self.dir / f"{name}.png"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        self.files.append((path.name, caption))
        return path


def _target_line(ax, target, orient="v", label=True):
    f = ax.axvline if orient == "v" else ax.axhline
    f(target, color=ASSUME, ls="--", lw=1.2, label="target (assumption)" if label else None)


def terminal_wealth(fw, results, mode, policy, target, contributed):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    allv = np.concatenate([r.terminal for (m, p, n), r in results.items() if m == mode and p == policy])
    lo, hi = np.percentile(allv, [0.5, 99.5])
    bins = np.geomspace(max(lo, 1e4), hi, 90)
    for (m, p, name), r in results.items():
        if m == mode and p == policy:
            ax.hist(r.terminal, bins=bins, histtype="step", lw=1.6, density=True, color=fw.color[name],
                    label=f"{name}  P={r.summary['p_target_at_horizon']:.1%}")
    _target_line(ax, target)
    ax.axvline(contributed, color=ASSUME, ls=":", lw=1.2, label="total contributed")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(dollars)
    ax.set_yticks([])
    ax.set_xlabel(f"simulated terminal wealth at month {fw.horizon_months} (nominal USD, log scale)")
    ax.set_title(f"Simulated terminal wealth by model ({mode.replace('_', ' ')}, {policy} rebalancing)")
    ax.legend(fontsize=7.5, loc="upper left")
    return fw.save(fig, f"terminal_wealth_{mode}", "Simulated terminal-wealth densities (log scale). "
                   "Dashed: assumed target; dotted: total contributed capital.")


def target_probabilities(fw, summary: pd.DataFrame, policy, unc: pd.DataFrame | None):
    d = summary[summary.policy == policy]
    models = list(dict.fromkeys(d.model))
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(models) + 1.4))
    for i, name in enumerate(models):
        c = fw.color[name]
        a = d[(d.model == name) & (d["mode"] == "common_expected_returns")]
        b = d[(d.model == name) & (d["mode"] == "model_own_drift")]
        y = len(models) - 1 - i
        if unc is not None and name in set(unc.model) and "p_target_q05" in unc:
            u = unc[unc.model == name].iloc[0]
            ax.plot([u.p_target_q05, u.p_target_q95], [y, y], color=c, lw=7, alpha=0.25, solid_capstyle="round",
                    label="parameter-uncertainty 5-95%" if i == 0 else None)
        if len(a):
            a = a.iloc[0]
            ax.errorbar(a.p_target_at_horizon, y, xerr=[[a.p_target_at_horizon - a.mc_ci95_low],
                        [a.mc_ci95_high - a.p_target_at_horizon]], fmt="o", ms=7, color=c, ecolor=INK2,
                        elinewidth=1, capsize=3, label="Mode A (common expected returns) ± MC 95% CI" if i == 0 else None)
            ax.annotate(f"{a.p_target_at_horizon:.1%}", (a.p_target_at_horizon, y), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=7.5, color=INK)
        if len(b):
            ax.plot(b.iloc[0].p_target_at_horizon, y, "o", ms=7, mfc=SURFACE, mec=c, mew=1.8,
                    label="Mode B (model's own drift)" if i == 0 else None)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models[::-1])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel(f"P(terminal wealth ≥ target at month {fw.horizon_months})")
    ax.set_title("Target probability by model: Monte Carlo error vs parameter uncertainty")
    ax.legend(fontsize=7.5, loc="lower right")
    return fw.save(fig, "target_probability", "Filled: Mode A with Monte Carlo 95% interval (tiny); hollow: "
                   "Mode B; shaded bar: 5-95% range across parameter draws (epistemic).")


def fan_charts(fw, results, mode, policy, target, contrib_months):
    items = [(n, r) for (m, p, n), r in results.items() if m == mode and p == policy]
    k = len(items)
    cols = 4 if k > 4 else k
    rows = -(-k // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.5 * rows), sharey=True, squeeze=False)
    for ax in axes.ravel()[k:]:
        ax.axis("off")
    for ax, (name, r) in zip(axes.ravel(), items):
        q = dict(zip(r.fan_q, r.fan))
        t = np.arange(r.fan.shape[1]) / 12
        c = fw.color[name]
        ax.fill_between(t, q[5], q[95], color=c, alpha=0.15, lw=0)
        ax.fill_between(t, q[25], q[75], color=c, alpha=0.30, lw=0)
        ax.plot(t, q[50], color=c, lw=1.8)
        ax.axhline(target, color=ASSUME, ls="--", lw=1)
        for cm in contrib_months:
            ax.axvline(cm / 12, color=ASSUME, ls=":", lw=1)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(dollars)
        ax.set_title(name, fontsize=8.5)
        ax.set_xlabel("years")
    fig.suptitle(f"Simulated wealth percentiles through time (5-95 and 25-75%, median; {mode.replace('_', ' ')})",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    return fw.save(fig, f"fan_charts_{mode}", "Wealth percentile fans per model. Dashed: target (assumption); "
                   "dotted: contribution month.")


def example_paths(fw, r, target):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    t = np.arange(r.examples.shape[1]) / 12
    for w in r.examples:
        ax.plot(t, w, color=fw.color[r.model], lw=0.7, alpha=0.45)
    ax.plot(t, dict(zip(r.fan_q, r.fan))[50], color=INK, lw=1.6, label="median across all paths")
    _target_line(ax, target, "h")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(dollars)
    ax.set_xlabel("years")
    ax.set_title(f"Example simulated wealth paths: {r.model} ({r.mode.replace('_', ' ')}, {r.policy})")
    ax.legend(fontsize=7.5)
    return fw.save(fig, "example_paths", "Individual simulated paths (thin), not forecasts.")


def drawdowns(fw, results, mode, policy):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.linspace(0, 1, 51)
    for (m, p, name), r in results.items():
        if m == mode and p == policy:
            ax.hist(r.max_dd, bins=bins, histtype="step", density=True, lw=1.5, color=fw.color[name],
                    label=f"{name}  median {np.median(r.max_dd):.0%}")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_yticks([])
    ax.set_xlabel(f"maximum drawdown of the time-weighted portfolio index over {fw.horizon_months} months (simulated)")
    ax.set_title("Maximum drawdown distribution by model")
    ax.legend(fontsize=7.5)
    return fw.save(fig, "max_drawdown", "Drawdowns on the time-weighted index (contributions excluded).")


def return_distribution(fw, diag):
    s = diag["samples"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    allx = np.concatenate(list(s.values()))
    bins = np.linspace(np.quantile(allx, 0.001), np.quantile(allx, 0.999), 70)
    for name, x in s.items():
        if name == "historical":
            continue
        ax.hist(x, bins=bins, histtype="step", density=True, lw=1.2, color=fw.color[name], label=name)
    ax.hist(s["historical"], bins=bins, density=True, color=INK, alpha=0.18, label=f"historical ({len(s['historical'])} months)")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("monthly portfolio log return")
    ax.set_ylabel("density (log scale)")
    ax.set_title("Historical vs simulated monthly return distributions (own drift, stationary start)")
    ax.legend(fontsize=7)
    return fw.save(fig, "return_distribution", "Gray fill: historical; lines: simulated. Log density shows the tails.")


def vol_clustering(fw, diag):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    lags = np.arange(1, 13)
    for name, a in diag["acf_abs"].items():
        if name == "historical":
            ax.plot(lags, a, color=INK, lw=2.2, marker="o", ms=4, label="historical")
        else:
            ax.plot(lags, a, color=fw.color[name], lw=1.4, label=name)
    n = diag["n_hist_months"]
    ax.axhspan(-1.96 / np.sqrt(n), 1.96 / np.sqrt(n), color=GRID, alpha=0.6, lw=0,
               label="±1.96/√T band (no clustering)")
    ax.set_xlabel("lag (months)")
    ax.set_ylabel("autocorrelation of |monthly return|")
    ax.set_title("Volatility clustering: historical vs simulated")
    ax.legend(fontsize=7, ncol=2)
    return fw.save(fig, "volatility_clustering", "Autocorrelation of absolute portfolio returns.")


def correlation_behaviour(fw, diag):
    t = diag["table"]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(t) + 1.3))
    for i, (name, row) in enumerate(t.iterrows()):
        y = len(t) - 1 - i
        c = INK if name == "historical" else fw.color[name]
        ax.plot([row.avg_corr_other_months, row.avg_corr_crash_months], [y, y], color=c, lw=1.2)
        ax.plot(row.avg_corr_other_months, y, "o", mfc=SURFACE, mec=c, mew=1.6, ms=7,
                label="other months" if i == 0 else None)
        ax.plot(row.avg_corr_crash_months, y, "o", color=c, ms=7, label="worst-20% portfolio months" if i == 0 else None)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(list(t.index)[::-1])
    ax.set_xlabel("average pairwise correlation of monthly asset returns")
    ax.set_title("Do correlations rise when the portfolio falls?")
    ax.legend(fontsize=7.5, loc="lower right")
    return fw.save(fig, "correlation_behaviour", "Hollow: other months; filled: worst-quintile portfolio months.")


def regime_panels(fw, model, factor_monthly):
    P = model.P
    S = P.shape[0]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.0), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    ax.imshow(P, cmap=cmap, vmin=0, vmax=1)
    for i in range(S):
        for j in range(S):
            ax.text(j, i, f"{P[i, j]:.3f}", ha="center", va="center", fontsize=9,
                    color="#ffffff" if P[i, j] > 0.55 else INK)
    names = ["calm", "stress"] if S == 2 else [f"state {s}" for s in range(S)]
    ax.set_xticks(range(S)); ax.set_xticklabels([f"to {n}" for n in names])
    ax.set_yticks(range(S)); ax.set_yticklabels([f"from {n}" for n in names])
    ax.grid(False)
    ax.set_title("Estimated monthly transition matrix")
    ax = axes[1]
    dur = model.durations()
    ax.bar(names, dur, color=[PALETTE[0], PALETTE[7]][:S] if S == 2 else PALETTE[:S], width=0.5)
    for i, v in enumerate(dur):
        ax.text(i, v, f"{v:.1f} mo", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_ylabel("expected duration (months) = 1/(1-p_ii)")
    ax.set_title("Expected regime durations (estimate)")
    fig.tight_layout()
    fw.save(fig, "regime_transition", "Primary model: estimated transition probabilities and durations.")

    fig, (ax, axm) = plt.subplots(2, 1, figsize=(9, 4.4), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
    idx = model.gamma.index.to_timestamp()
    ax.fill_between(idx, model.gamma.iloc[:, -1].values, step="mid", color=PALETTE[7], alpha=0.35, lw=0,
                    label="smoothed P(stress) (estimate, uses full sample)")
    filt = model.filtered.iloc[:, -1]
    ax.plot(filt.index.to_timestamp(), filt.values, color=PALETTE[7], lw=0.8, label="filtered P(stress) (real-time)")
    ax.set_ylim(0, 1)
    ax.set_ylabel("probability")
    ax.set_title("Regime probability history (primary model)")
    ax.legend(fontsize=7.5, loc="upper left")
    axm.plot(idx, np.log1p(factor_monthly.iloc[:, 0].reindex(model.gamma.index)).values, color=INK, lw=0.6)
    axm.yaxis.set_major_formatter(PercentFormatter(1.0))
    axm.set_ylabel("market log return")
    axm.set_title("Historical monthly market factor return", fontsize=8.5)
    fig.tight_layout()
    return fw.save(fig, "regime_history", "Smoothed (in-sample) and filtered (real-time) stress probabilities; "
                   "historical market returns below.")


def line_sensitivity(fw, df, x, name, title, xlabel, by="model", xfmt=None, assumption_note=""):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    groups = [(k, g) for k, g in df.groupby(by, sort=False)] if by in df else [(None, df)]
    for k, g in groups:
        g = g[pd.to_numeric(g[x], errors="coerce").notna()]
        c = fw.color.get(k, PALETTE[0])
        ax.errorbar(g[x].astype(float), g.p_target, yerr=1.96 * g.mc_se, color=c, marker="o", ms=5, lw=1.6,
                    elinewidth=0.8, capsize=2, label=k)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    if xfmt == "pct":
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"P(target at month {fw.horizon_months})")
    ax.set_title(title)
    if by in df:
        ax.legend(fontsize=7.5)
    return fw.save(fig, name, title + (f" - {assumption_note}" if assumption_note else ""))


def crisis_heatmap(fw, df):
    d = df[df.get("estimated", pd.Series(False, index=df.index)).fillna(False) != True]  # noqa: E712
    piv = d.pivot(index="p_calm_to_stress", columns="p_stress_to_stress", values="p_target")
    fig, ax = plt.subplots(figsize=(6, 3.4))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    im = ax.imshow(piv.values, cmap=cmap, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if v > np.nanmean(piv.values) else INK)
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels([f"{c:g}" for c in piv.index])
    ax.set_xlabel("ASSUMED monthly stress persistence P(stress→stress)")
    ax.set_ylabel("ASSUMED monthly P(calm→stress)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="P(target)", format=PercentFormatter(1.0))
    est = df[df.get("estimated", pd.Series(False, index=df.index)).fillna(False) == True]  # noqa: E712
    t = "Crisis frequency & persistence scenarios (primary model)"
    if len(est):
        e = est.iloc[0]
        t += f"\nestimated: P(calm→stress)={e.p_calm_to_stress:.3f}, P(stress→stress)={e.p_stress_to_stress:.3f} → {e.p_target:.1%}"
    ax.set_title(t, fontsize=9)
    return fw.save(fig, "sensitivity_crisis", "Assumed transition-probability scenarios (not estimates).")


def backtest_panels(fw, summary: pd.DataFrame, records: pd.DataFrame):
    for target, g in summary.groupby("target"):
        g1 = g[g.horizon_months == 1]
        if g1.empty:
            continue
        models = list(g1.model)
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 0.42 * len(models) + 1.6))
        ax = axes[0]
        best = g1.mean_crps.min()
        for i, (_, r) in enumerate(g1.iterrows()):
            y = len(models) - 1 - i
            ax.barh(y, r.mean_crps / best - 1, color=fw.color.get(r.model, PALETTE[0]), height=0.6)
            ax.text(r.mean_crps / best - 1, y, f" {r.mean_crps:.4f}", va="center", fontsize=7, color=INK)
        ax.set_yticks(range(len(models))); ax.set_yticklabels(models[::-1])
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_xlabel("mean CRPS relative to best model (lower is better)")
        ax.set_title(f"1-month out-of-sample CRPS ({target})")
        ax = axes[1]
        for i, (_, r) in enumerate(g1.iterrows()):
            y = len(models) - 1 - i
            for q, mk in (("0.95", "o"), ("0.99", "s")):
                ax.plot(r[f"var{q}_hit_rate"], y, mk, color=fw.color.get(r.model, PALETTE[0]), ms=6,
                        mfc=SURFACE if q == "0.99" else None, label=f"VaR {float(q):.0%} hit rate" if i == 0 else None)
        ax.axvline(0.05, color=ASSUME, ls="--", lw=1, label="expected 5%")
        ax.axvline(0.01, color=ASSUME, ls=":", lw=1, label="expected 1%")
        ax.set_yticks(range(len(models))); ax.set_yticklabels([])
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_xlabel("share of months below predicted VaR")
        ax.set_title("Tail coverage")
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fw.save(fig, f"backtest_scores_{target}", f"Walk-forward 1-month scores, target {target}.")

        rec = records[(records.target == target) & (records.horizon == 1)]
        k = rec.model.nunique()
        cols = 4 if k > 4 else k
        rows = -(-k // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.0 * rows), sharey=True, squeeze=False)
        for ax in axes.ravel()[k:]:
            ax.axis("off")
        for ax, (name, gg) in zip(axes.ravel(), rec.groupby("model", sort=False)):
            ax.hist(gg.pit, bins=10, range=(0, 1), color=fw.color.get(name, PALETTE[0]), rwidth=0.9)
            ax.axhline(len(gg) / 10, color=ASSUME, ls="--", lw=1)
            ax.set_title(name, fontsize=8)
            ax.set_xticks([0, 0.5, 1])
        fig.suptitle(f"PIT histograms, 1-month forecasts ({target}); dashed = uniform (calibrated)",
                     fontsize=9.5, fontweight="bold")
        fig.tight_layout()
        fw.save(fig, f"backtest_pit_{target}", "Probability integral transforms: flat = calibrated, "
                "U-shape = too narrow, hump = too wide.")


def parameter_stability(fw, params: pd.DataFrame, model: str):
    p = params[params.model == model]
    if p.empty:
        return
    p = p[p.target == p.target.iloc[0]]
    cols = [c for c in p.columns if c not in ("target", "model", "refit_month") and p[c].notna().all()][:8]
    k = len(cols)
    fig, axes = plt.subplots(-(-k // 4), min(4, k), figsize=(2.6 * min(4, k), 2.0 * -(-k // 4)), squeeze=False)
    for ax in axes.ravel()[k:]:
        ax.axis("off")
    for ax, c in zip(axes.ravel(), cols):
        ax.plot(range(len(p)), p[c].values, color=fw.color.get(model, PALETTE[0]), marker="o", ms=4)
        ax.set_title(c, fontsize=7.5)
        ax.set_xticks(range(len(p)))
        ax.set_xticklabels(p.refit_month.str[:4], rotation=90, fontsize=6)
    fig.suptitle(f"Parameter stability across walk-forward refits: {model}", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    fw.save(fig, f"parameter_stability_{model}", "Estimates at each refit date (expanding window).")
