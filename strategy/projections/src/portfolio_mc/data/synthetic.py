"""SYNTHETIC example market with KNOWN parameters (for software validation only)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TRUTH = {
    "P_daily": [[0.996, 0.004], [0.015, 0.985]],
    "market_mu_daily": [0.0008, -0.0010],
    "market_garch_alpha": 0.07, "market_garch_beta": 0.91,
    "market_uncond_vol_annual": [0.13, 0.36],
    "market_nu": 5.0,
    "jump_lambda_per_year": 1.0, "jump_mean": -0.035, "jump_sd": 0.025,
    "smb_corr_mkt": [0.10, 0.35], "smb_vol_annual": [0.08, 0.14],
    "hml_corr_mkt": [-0.10, 0.25], "hml_vol_annual": [0.08, 0.15],
    "factor_nu": 6.0, "idio_nu": 4.0, "sector_daily_sd": 0.006,
}
SECTORS = ["Technology", "Health Care", "Energy", "Financials", "Industrials", "Consumer Staples"]


def generate(out_dir: Path, seed: int = 20261106, start="2000-01-03", end="2025-12-31") -> dict:
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range(start, end)
    T = len(dates)
    t = TRUTH
    P = np.array(t["P_daily"])
    s = np.empty(T, dtype=int)
    s[0] = 0
    u = rng.random(T)
    for i in range(1, T):
        s[i] = int(u[i] > P[s[i - 1], 0])
    a, b = t["market_garch_alpha"], t["market_garch_beta"]
    unc = (np.array(t["market_uncond_vol_annual"]) ** 2) / 252
    omega = unc * (1 - a - b)
    nu = t["market_nu"]
    z = rng.standard_t(nu, T) * np.sqrt((nu - 2) / nu)
    h = unc.copy()
    mkt = np.empty(T)
    for i in range(T):
        eps = np.sqrt(h[s[i]]) * z[i]
        mkt[i] = t["market_mu_daily"][s[i]] + eps
        h = omega + a * eps ** 2 + b * h
    lam = t["jump_lambda_per_year"] / 252
    nj = rng.poisson(lam, T)
    mkt += nj * t["jump_mean"] + np.sqrt(nj) * t["jump_sd"] * rng.standard_normal(T)
    fnu = t["factor_nu"]

    def factor(corr, vol):
        corr, vol = np.array(corr)[s], np.array(vol)[s] / np.sqrt(252)
        mvol = np.sqrt(unc)[s]
        e = rng.standard_t(fnu, T) * np.sqrt((fnu - 2) / fnu)
        return corr * vol / mvol * (mkt - mkt.mean()) + vol * np.sqrt(1 - corr ** 2) * e
    smb = factor(t["smb_corr_mkt"], t["smb_vol_annual"])
    hml = factor(t["hml_corr_mkt"], t["hml_vol_annual"])
    # factor files hold SIMPLE returns; the processes above are log returns
    fac = pd.DataFrame({"MKT": np.expm1(mkt), "SMB": np.expm1(smb), "HML": np.expm1(hml)}, index=dates)

    N = 30
    names = [f"SYN{i:02d}" for i in range(1, N + 1)]
    sector = [SECTORS[i % len(SECTORS)] for i in range(N)]
    tilt = {"Technology": 0.35, "Health Care": -0.1, "Energy": 0.1, "Financials": 0.15,
            "Industrials": 0.05, "Consumer Staples": -0.35}
    beta_m = np.clip(1.0 + np.array([tilt[x] for x in sector]) + rng.normal(0, 0.15, N), 0.4, 1.8)
    beta_s = rng.normal(0.1, 0.3, N)
    beta_h = rng.normal(0.0, 0.3, N)
    idio_sd = rng.uniform(0.010, 0.022, N)
    inu = t["idio_nu"]
    sec_shock = {x: rng.standard_t(6, T) * np.sqrt(4 / 6) * t["sector_daily_sd"] for x in SECTORS}
    R = np.empty((T, N))
    for i in range(N):
        e = rng.standard_t(inu, T) * np.sqrt((inu - 2) / inu) * idio_sd[i]
        R[:, i] = (beta_m[i] * mkt + beta_s[i] * smb + beta_h[i] * hml + sec_shock[sector[i]] + e
                   - 0.5 * idio_sd[i] ** 2)
    px = pd.DataFrame(100 * np.exp(np.cumsum(R, axis=0)), index=dates, columns=names)
    px.loc[px.index < "2016-01-01", "SYN30"] = np.nan
    gap = px.index[(px.index >= "2010-03-08") & (px.index <= "2010-03-12")]
    px.loc[gap, "SYN07"] = np.nan

    px.round(6).rename_axis("date").to_csv(out_dir / "synthetic_asset_prices_daily.csv")
    fac.round(10).rename_axis("date").to_csv(out_dir / "synthetic_factor_returns_daily.csv")
    pd.DataFrame({"ticker": names, "sector": sector}).to_csv(out_dir / "synthetic_sectors.csv", index=False)
    # illustrative SYNTHETIC portfolio: 25 assets, sector-balanced, 2% cash (not anyone's holdings)
    held = names[:25]
    raw = np.array([1.0 + 0.5 * (i % 3) for i in range(25)])
    wts = 0.98 * raw / raw.sum()
    wdf = pd.DataFrame({"ticker": held + ["CASH"], "weight": list(wts) + [0.02]})
    wdf["weight"] = wdf["weight"].round(10)
    wdf.loc[wdf.index[-1], "weight"] = 1.0 - wdf["weight"].iloc[:-1].sum()
    wdf.to_csv(out_dir / "synthetic_portfolio_weights.csv", index=False)
    sec_t = (pd.DataFrame({"sector": [sector[i] for i in range(25)], "w": wts})
             .groupby("sector").w.sum().rename("target").reset_index())
    sec_t.to_csv(out_dir / "synthetic_sector_targets.csv", index=False)
    truth = dict(TRUTH, betas_mkt=dict(zip(names, beta_m.round(4))), seed=seed,
                 realized_stress_fraction=float(s.mean()))
    (out_dir / "synthetic_truth.json").write_text(json.dumps(truth, indent=2))
    (out_dir / "SYNTHETIC_DATA__NOT_REAL.txt").write_text(
        "Every file with the synthetic_ prefix in this directory was produced by "
        "portfolio_mc.data.synthetic.generate from a known random process. It is NOT market data "
        "and no result computed from it describes real markets or real portfolio performance.\n")
    return truth
