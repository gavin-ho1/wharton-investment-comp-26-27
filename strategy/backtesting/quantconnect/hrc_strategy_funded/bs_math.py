"""Allocation helpers for QuantConnect."""
# Source: asset-allocation/bayes_stein.py
# SHA256: 475b52653ba20ff77838bc8f931ade3c21ddfc094d52b78848201e7d0451bed5
import numpy as np
import pandas as pd
PARAM_COLS = ["v0", "theta", "kappa", "xi", "rho", "lam", "mu_j", "sig_j"]

def _make_psd(matrix, floor=1e-10):
    """Symmetrizes a matrix and clips negative eigenvalues so it is usable in Cholesky."""
    a = np.asarray(matrix, dtype=float)
    a = (a + a.T) / 2.0
    vals, vecs = np.linalg.eigh(a)
    if vals.min() > floor:
        return a
    vals = np.clip(vals, floor, None)
    out = vecs @ np.diag(vals) @ vecs.T
    return (out + out.T) / 2.0


def ledoit_wolf_correlation(returns):
    """
    Ledoit-Wolf shrinkage of the correlation matrix toward a constant-correlation target.
    Keeps each asset's own volatility and pulls only the noisy pairwise correlations in.
    Returns (correlation DataFrame, shrinkage intensity delta).
    """
    X = returns.values.astype(float)
    T, N = X.shape
    if N < 2:                                   # nothing to shrink with one asset
        return pd.DataFrame(np.eye(N), index=returns.columns, columns=returns.columns), 0.0
    sd = X.std(axis=0, ddof=1)
    sd = np.where(sd <= 0, 1.0, sd)
    Z = (X - X.mean(axis=0)) / sd
    S = (Z.T @ Z) / T                                   # sample correlation

    rbar = (S.sum() - np.trace(S)) / (N * (N - 1))
    F = np.full((N, N), rbar)
    np.fill_diagonal(F, 1.0)

    # Ledoit-Wolf (2003) optimal intensity for this target
    diffs = Z[:, :, None] * Z[:, None, :] - S[None, :, :]
    pi_hat = (diffs ** 2).sum() / T
    rho_hat = ((Z ** 2 - 1.0) ** 2).sum() / T
    off = ~np.eye(N, dtype=bool)
    gamma_hat = ((S - F) ** 2)[off].sum()
    delta = 0.0 if gamma_hat <= 0 else float(np.clip(((pi_hat - rho_hat) / gamma_hat) / T, 0.0, 1.0))

    C = _make_psd(delta * F + (1.0 - delta) * S)
    d = np.sqrt(np.diag(C))
    C = C / np.outer(d, d)
    np.fill_diagonal(C, 1.0)
    return pd.DataFrame(C, index=returns.columns, columns=returns.columns), delta


def covariance_from_correlation(corr, vols):
    """Sigma = D C D, with each asset keeping its own volatility."""
    v = vols.reindex(corr.index).values
    return pd.DataFrame(corr.values * np.outer(v, v), index=corr.index, columns=corr.columns)


def _calibrate_one(x, periods, jump_z, rv_window, ewma_lambda):
    """x = array of log returns for one asset."""
    T = len(x)
    dt = 1.0 / periods
    years = T * dt
    s = pd.Series(x)

    # 1) Jumps: moves far bigger than the recent typical move (robust trailing scale)
    glob_med = s.median()
    glob_mad = max((s - glob_med).abs().median() * 1.4826, 1e-8)
    med = s.rolling(63, min_periods=20).median().shift(1).fillna(glob_med)
    dev = (s - med).abs()
    mad = (dev.rolling(63, min_periods=20).median().shift(1) * 1.4826).fillna(glob_mad).clip(lower=1e-8)
    z = (dev / mad).values
    is_jump = z > jump_z
    max_jumps = int(0.03 * T)
    if is_jump.sum() > max_jumps:
        is_jump = z >= (np.sort(z)[::-1][max_jumps - 1] if max_jumps > 0 else np.inf)

    if is_jump.sum() >= 3:
        xj = x[is_jump]
        lam = min(is_jump.sum() / years, 20.0)
        mu_j = float(xj.mean())
        sig_j = float(max(xj.std(ddof=1), 0.01))
    else:
        lam, mu_j, sig_j = 0.0, 0.0, 0.01

    # 2) Diffusive part: demeaned returns with jump days removed
    x_d = x - x[~is_jump].mean()
    x_d[is_jump] = 0.0

    # 3) Variance process from block realized variance
    nb = T // rv_window
    delta = rv_window * dt
    xb = x_d[:nb * rv_window].reshape(nb, rv_window)
    rv = (xb ** 2).sum(axis=1) / delta
    ret_b = xb.sum(axis=1)
    theta = float(max(rv.mean(), 1e-6))

    if nb >= 8 and rv.std() > 0:
        b = float(np.clip(np.polyfit(rv[:-1], rv[1:], 1)[0], 0.1, 0.99))
        kappa = float(np.clip(-np.log(b) / delta, 0.5, 20.0))
        e = rv[1:] - (theta + b * (rv[:-1] - theta))
        noise_var = 2.0 * np.mean(rv ** 2) / rv_window * (1.0 + b ** 2)
        var_true = max(e.var() - noise_var, 0.1 * e.var())
        xi = float(np.clip(np.sqrt(var_true / (theta * delta)), 0.05,
                           max(np.sqrt(2.0 * kappa * theta), 0.06)))
        dv = rv[1:] - rv[:-1]
        c = np.corrcoef(ret_b[1:], dv)[0, 1]
        rho = float(np.clip(c if np.isfinite(c) else -0.5, -0.95, 0.3))
    else:
        kappa, rho = 3.0, -0.5
        xi = float(min(0.5, np.sqrt(2.0 * kappa * theta)))

    # 4) Current variance state
    ew = pd.Series(x_d ** 2).ewm(alpha=1.0 - ewma_lambda, adjust=False).mean().iloc[-1] * periods
    v0 = float(np.clip(ew, 0.2 * theta, 5.0 * theta))

    return {"v0": v0, "theta": theta, "kappa": kappa, "xi": xi, "rho": rho,
            "lam": float(lam), "mu_j": mu_j, "sig_j": sig_j}


def calibrate_bates(returns_df, periods, jump_z=4.0, ewma_lambda=0.94):
    """Per-asset Bates parameters from a DataFrame of simple returns."""
    rv_window = 21 if periods >= 200 else 4
    rows = {}
    for col in returns_df.columns:
        x = np.log1p(returns_df[col].dropna().values)
        rows[col] = _calibrate_one(x, periods, jump_z, rv_window, ewma_lambda)
    return pd.DataFrame.from_dict(rows, orient="index")[PARAM_COLS]


def simulate_bates(params, corr, drift, periods, years, n_paths, seed=42, weight_sets=None,
                   return_cov=True, return_cagr=True):
    """Simulates n_paths futures for all assets at once."""
    N = len(params)
    steps = int(round(years * periods))
    dt = 1.0 / periods
    sq = np.sqrt(dt)
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(_make_psd(np.asarray(corr)) + 1e-10 * np.eye(N))

    v0, theta, kappa = params["v0"].values, params["theta"].values, params["kappa"].values
    xi, rho = params["xi"].values, params["rho"].values
    lam, mu_j, sig_j = params["lam"].values, params["mu_j"].values, params["sig_j"].values
    k = np.exp(mu_j + 0.5 * sig_j ** 2) - 1.0            # average jump size (compensator)
    # drift is an ANNUAL SIMPLE return, so it enters as a log drift: E[exp(x)] = 1 + drift.
    comp = np.log1p(np.asarray(drift, dtype=float)) - lam * k
    srho = np.sqrt(1.0 - rho ** 2)

    W = {name: np.asarray(wv, dtype=float) for name, wv in (weight_sets or {}).items()}
    port = {name: np.empty((n_paths, steps), dtype=np.float32) for name in W}
    v = np.tile(v0, (n_paths, 1))
    sum_r = np.zeros(N)
    sum_rr = np.zeros((N, N))
    sum_x = np.zeros(N)
    sum_xx = np.zeros(N)
    log_growth = np.zeros((n_paths, N)) if return_cagr else None

    for t in range(steps):
        vp = np.maximum(v, 0.0)                          # full-truncation Euler scheme
        sv = np.sqrt(vp)
        Z = rng.standard_normal((n_paths, N)) @ L.T      # correlated price shocks
        Zv = rho * Z + srho * rng.standard_normal((n_paths, N))
        nj = rng.poisson(lam * dt, size=(n_paths, N))
        J = nj * mu_j + np.sqrt(nj) * sig_j * rng.standard_normal((n_paths, N))
        x = (comp - 0.5 * vp) * dt + sv * sq * Z + J     # log return
        v = v + kappa * (theta - vp) * dt + xi * sv * sq * Zv
        R = np.expm1(x)                                  # simple return
        if return_cov:
            sum_r += R.sum(axis=0)
            sum_rr += R.T @ R
            sum_x += x.sum(axis=0)
            sum_xx += (x * x).sum(axis=0)
        if return_cagr:
            log_growth += np.log1p(R)                    # per-path, per-asset cumulative growth
        for name, wv in W.items():
            port[name][:, t] = R @ wv

    out = {"portfolios": port}
    if return_cov:
        M = n_paths * steps
        mean = sum_r / M
        m1 = sum_x / M
        v1 = np.maximum(sum_xx / M - m1 ** 2, 0.0)
        # E[annual simple return] implied by the simulated log returns: exact for iid
        # lognormal steps, a moment match otherwise (stochastic volatility makes steps
        # dependent, so this is an approximation, not an identity).
        out["mean_annual"] = np.exp(periods * m1 + 0.5 * periods * v1) - 1.0
        out["cov"] = (sum_rr / M - np.outer(mean, mean)) * periods
    if return_cagr:
        cagr = np.exp(log_growth / years) - 1.0          # path CAGR over the full horizon
        out["cagr_annual"] = cagr.mean(axis=0)
        out["cagr_median"] = np.median(cagr, axis=0)
    return out


def bayes_stein(mu, cov, n_obs, method="jorion"):
    """Jorion (1986) Bayes-Stein shrinkage toward the minimum-variance portfolio return."""
    names = list(cov.index)
    m = mu.reindex(names).values.astype(float)
    N = len(names)
    S = _make_psd(cov.values)

    if method == "jorion":
        if n_obs <= N + 2:
            raise ValueError(f"Jorion needs T > N + 2 (have T={n_obs}, N={N}); "
                             "use BS_METHOD='classic' or a longer window.")
        S = S * (n_obs / (n_obs - N - 2.0))
    elif method != "classic":
        raise ValueError(f"Unknown BS_METHOD '{method}'; use jorion or classic.")

    S_inv = np.linalg.pinv(S)
    ones = np.ones(N)
    mu0 = float(ones @ S_inv @ m / (ones @ S_inv @ ones))
    dev = m - mu0
    stat = float(dev @ S_inv @ dev)

    phi = (N + 2.0) / ((N + 2.0) + n_obs * stat) if stat > 0 else 1.0
    phi = float(np.clip(phi, 0.0, 1.0))
    mu_bs = (1.0 - phi) * m + phi * mu0
    return pd.Series(mu_bs, index=names), mu0, phi
