"""Command-line interface."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import yaml

from portfolio_mc import pipeline as pl
from portfolio_mc.config import load_config


def _lc(args):
    ov = {}
    for item in args.set or []:
        k, _, v = item.partition("=")
        ov[k] = yaml.safe_load(v)
    return load_config(args.config, ov)


def cmd_fit(args):
    ctx = pl.setup(_lc(args), "fit")
    fitted = pl.fit_models(ctx, refit=args.refit)
    for n, m in fitted.items():
        d = m.diagnostics()
        short = {k: d[k] for k in list(d)[:6]}
        print(f"[fit] {n}: {json.dumps(short, default=str)[:400]}")
    return ctx, fitted


def cmd_simulate(args):
    ctx = pl.setup(_lc(args), "simulate")
    fitted = pl.fit_models(ctx, [ctx.cfg.primary_model])
    pl.compare(ctx, fitted, [ctx.cfg.primary_model], tag="simulate")
    _print_headline(ctx, "simulate")


def cmd_compare(args):
    ctx = pl.setup(_lc(args), "compare")
    fitted = pl.fit_models(ctx)
    pl.compare(ctx, fitted)
    _print_headline(ctx, "compare")


def _print_headline(ctx, tag):
    import pandas as pd
    d = pd.read_csv(ctx.out / f"{tag}_summary.csv")
    d = d[d.policy == ctx.cfg.accounting.primary_policy]
    cols = ["model", "mode", "p_target_at_horizon", "mc_ci95_low", "mc_ci95_high", "median_terminal",
            "p5_terminal", "p_below_contributed", "p50_max_drawdown", "stationary_expected_annual_return_portfolio"]
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.float_format", "{:.4f}".format):
        print(d[cols].to_string(index=False))
    if ctx.cfg.run.synthetic_data:
        print("*** SYNTHETIC DATA: these numbers do not describe real markets ***")


def cmd_backtest(args):
    from portfolio_mc.backtesting.walkforward import run_backtest
    ctx = pl.setup(_lc(args), "backtest")
    r = run_backtest(ctx.lc, ctx.data, ctx.port, log=pl.log)
    r["records"].to_csv(ctx.out / "backtest_records.csv", index=False)
    r["summary"].to_csv(ctx.out / "backtest_summary.csv", index=False)
    r["parameters"].to_csv(ctx.out / "backtest_parameters.csv", index=False)
    pl.write_json(ctx.out / "backtest_targets.json", r["targets"])
    from portfolio_mc.provenance import stamp_stage
    stamp_stage(ctx,"backtest",["backtest_records.csv","backtest_summary.csv","backtest_parameters.csv","backtest_targets.json"])
    import pandas as pd
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(r["summary"][["target", "model", "horizon_months", "n_forecasts", "mean_crps", "median_log_score_kde",
                            "pit_ks_stat", "var0.95_hit_rate", "var0.99_hit_rate", "coverage0.9"]].round(4).to_string(index=False))


def cmd_uncertainty(args):
    from portfolio_mc.uncertainty.epistemic import run_uncertainty
    ctx = pl.setup(_lc(args), "uncertainty")
    fitted = pl.fit_models(ctx, list(ctx.cfg.uncertainty.models))
    r = run_uncertainty(ctx.lc, ctx.data, ctx.port, ctx.er, fitted, log=pl.log)
    r["draws"].to_csv(ctx.out / "uncertainty_draws.csv", index=False)
    r["summary"].to_csv(ctx.out / "uncertainty_summary.csv", index=False)
    from portfolio_mc.provenance import stamp_stage
    stamp_stage(ctx,"uncertainty",["uncertainty_draws.csv","uncertainty_summary.csv"])
    print(r["summary"].round(4).to_string(index=False))


def cmd_sensitivity(args):
    from portfolio_mc.sensitivity.analysis import run_sensitivity
    ctx = pl.setup(_lc(args), "sensitivity")
    fitted = pl.fit_models(ctx)
    r = run_sensitivity(ctx.lc, ctx.data, ctx.port, ctx.er, fitted, log=pl.log)
    for k, df in r.items():
        df.to_csv(ctx.out / f"sensitivity_{k}.csv", index=False)
        print(f"--- {k}\n{df.drop(columns=[c for c in df.columns if c.startswith('param_')]).round(4).to_string(index=False)}")

    from portfolio_mc.provenance import stamp_stage
    stamp_stage(ctx,"sensitivity",[f"sensitivity_{k}.csv" for k in r])


def cmd_diagnostics(args):
    from portfolio_mc.diagnostics.history_vs_sim import history_vs_simulation
    ctx = pl.setup(_lc(args), "diagnostics")
    fitted = pl.fit_models(ctx)
    d = history_vs_simulation(ctx.lc, ctx.data, ctx.port, fitted)
    d["table"].to_csv(ctx.out / "history_vs_sim.csv")
    with open(ctx.out / "history_vs_sim.pkl", "wb") as f:
        pickle.dump(d, f)
    from portfolio_mc.provenance import stamp_stage
    stamp_stage(ctx,"diagnostics",["history_vs_sim.csv","history_vs_sim.pkl"])
    print(d["table"].round(4).to_string())


def cmd_report(args):
    from portfolio_mc.reporting.report import build_report
    ctx = pl.setup(_lc(args), "report")
    fitted = pl.fit_models(ctx)
    p = build_report(ctx, fitted)
    print(f"report written: {p}")


def cmd_run_all(args):
    t0 = time.time()
    for f in (cmd_fit, cmd_compare, cmd_diagnostics, cmd_sensitivity, cmd_uncertainty, cmd_backtest, cmd_report):
        f(args)
    print(f"run-all finished in {(time.time() - t0) / 60:.1f} min")


def cmd_make_synthetic(args):
    from portfolio_mc.data.synthetic import generate
    lc = _lc(args)
    out = lc.resolve("data/examples")
    generate(out, seed=lc.cfg.run.random_seed)
    print(f"SYNTHETIC example data written to {out} (not market data)")


def cmd_import_wharton(args):
    from portfolio_mc.integration.wharton_adapter import import_wharton
    rep = import_wharton(Path(args.bayes_stein_dir), Path(args.sector_dir) if args.sector_dir else None, Path(args.out))
    print(json.dumps(rep, indent=2))


def cmd_fetch_yahoo(args):
    """Optional helper: Yahoo Finance adjusted closes (dividends and splits adjusted) for the
    tickers in a weights file. Free, unofficial data; check it before relying on it."""
    import pandas as pd
    import yfinance as yf
    t = [x for x in pd.read_csv(args.weights)["ticker"] if x != "CASH"]
    px = yf.download(t, start=args.start, auto_adjust=True, progress=False, threads=True)["Close"]
    missing = [x for x in t if x not in px.columns or px[x].notna().sum() == 0]
    if missing:
        raise SystemExit(f"no data for {missing}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    px.rename_axis("date").to_csv(args.out)
    print(f"wrote {px.shape} to {args.out}; first dates:\n{px.apply(lambda s: s.first_valid_index()).sort_values().tail(8)}")


def cmd_optimize(args):
    from portfolio_mc.integration.optimizer import run_optimizer
    ctx = pl.setup(_lc(args), "optimize")
    run_optimizer(ctx)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="portfolio_mc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"fit": cmd_fit, "simulate": cmd_simulate, "compare": cmd_compare, "backtest": cmd_backtest,
            "uncertainty": cmd_uncertainty, "sensitivity": cmd_sensitivity, "diagnostics": cmd_diagnostics,
            "report": cmd_report, "run-all": cmd_run_all, "make-synthetic": cmd_make_synthetic,
            "optimize": cmd_optimize}
    for name in cmds:
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--set", action="append", help="override an existing key: section.key=value")
        if name == "fit":
            p.add_argument("--refit", action="store_true", help="ignore cached fits")
    p = sub.add_parser("import-wharton")
    p.add_argument("--bayes-stein-dir", required=True)
    p.add_argument("--sector-dir")
    p.add_argument("--out", required=True)
    p = sub.add_parser("fetch-yahoo")
    p.add_argument("--weights", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--start", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "import-wharton":
        return cmd_import_wharton(args)
    if args.cmd == "fetch-yahoo":
        return cmd_fetch_yahoo(args)
    if not hasattr(args, "refit"):
        args.refit = False
    cmds[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
