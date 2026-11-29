"""Joint holding optimization with exact sector budgets and the full covariance."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def optimize_with_sector_budgets(mu, cov, sectors, budgets, max_w, min_w,
                                 objective, risk_aversion, rf):
    names = mu.index
    if not names.is_unique or set(cov.index) != set(names) or set(cov.columns) != set(names):
        raise ValueError("Expected unique assets and a covariance covering exactly those assets")
    sectors = pd.Series(sectors).reindex(names)
    budgets = pd.Series(budgets, dtype=float)
    if sectors.isna().any() or set(sectors) != set(budgets.index):
        raise ValueError("Sector labels and budget keys must match exactly")
    if not budgets.index.is_unique or not np.isfinite(budgets).all() or (budgets < 0).any():
        raise ValueError("Sector budgets must be unique, finite and nonnegative")
    if abs(budgets.sum() - 1.0) > 1e-9:
        raise ValueError("Sector budgets must sum to one")
    if not 0 <= min_w <= max_w <= 1:
        raise ValueError("Position bounds must satisfy 0 <= min_w <= max_w <= 1")
    S = cov.loc[names, names].to_numpy(dtype=float)
    m = mu.to_numpy(dtype=float)
    if not np.isfinite(S).all() or not np.isfinite(m).all():
        raise ValueError("Expected returns and covariance must be finite")
    if not np.allclose(S, S.T, atol=1e-12, rtol=1e-10):
        raise ValueError("Covariance must be symmetric")
    if np.linalg.eigvalsh(S).min() <= 0:
        raise ValueError("Covariance must be positive definite")

    A = np.array([(sectors == s).to_numpy(dtype=float) for s in budgets.index])
    lo, hi, x0 = (np.zeros(len(names)) for _ in range(3))
    notes = []
    for sector, budget in budgets.items():
        mask = (sectors == sector).to_numpy()
        n = int(mask.sum())
        if budget > n * max_w + 1e-9:
            raise ValueError(f"Sleeve '{sector}' budget {budget} exceeds position capacity {n * max_w}")
        if budget == 0:
            notes.append((sector, n, 0.0, 0.0, "zero"))
            continue
        lower = min(min_w, 0.90 * budget / n)
        upper = min(max_w, budget)
        lo[mask], hi[mask], x0[mask] = lower, upper, budget / n
        notes.append((sector, n, lower, upper, "scaled" if lower < min_w - 1e-12 else ""))

    if objective == "max_sharpe":
        def fun(w):
            return -(m @ w - rf) / np.sqrt(w @ S @ w)

        def jac(w):
            sd = np.sqrt(w @ S @ w)
            return -m / sd + (m @ w - rf) * (S @ w) / sd ** 3
    elif objective == "min_variance":
        def fun(w):
            return w @ S @ w

        def jac(w):
            return 2 * S @ w
    elif objective == "utility":
        def fun(w):
            return -(m @ w - 0.5 * risk_aversion * (w @ S @ w))

        def jac(w):
            return -m + risk_aversion * (S @ w)
    else:
        raise ValueError(f"Unknown objective: {objective}")

    # Sector equations imply sum(w)=1; adding that equation again is redundant.
    b = budgets.to_numpy()
    result = minimize(fun, x0, jac=jac, bounds=list(zip(lo, hi)),
                      constraints=[{"type": "eq", "fun": lambda w: A @ w - b,
                                    "jac": lambda w: A}],
                      method="SLSQP", options={"maxiter": 2000, "ftol": 1e-12})
    if not result.success:
        raise RuntimeError(f"Joint allocation failed: {result.message}")
    w = result.x
    if (np.max(np.abs(A @ w - b)) > 1e-9 or
            np.any(w < lo - 1e-9) or np.any(w > hi + 1e-9)):
        raise RuntimeError("Joint allocation violated sector budgets or position bounds")
    # Never repair an unsuccessful solution by renormalizing away its constraints.
    return pd.Series(w, index=names), notes
