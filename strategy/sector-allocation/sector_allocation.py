"""
GARCH-scenario entropy pooling -> max-Sharpe sector weights -> 7-year Monte Carlo.

Pipeline
  1. History    : 10y of daily prices for every ticker in assets.csv, rolled into
                  equal-weight sector-sleeve returns. Used only to *fit* models, never
                  directly as scenarios.
  2. GARCH prior: a GARCH(1,1)-t per sector captures volatility clustering; jointly
                  resampling whole days of standardised residuals (filtered historical
                  simulation) keeps cross-sector correlation and fat tails. Drift per
                  sector comes from CAPM (rf + beta x ERP), not the sample mean, so the
                  survivorship-inflated 10y returns don't leak into the prior.
                  10,000 simulated 7-year daily paths; each path's year-1 sector return
                  vector is one prior scenario, prior probability p = 1/N.
  3. Views      : sector predictions / stress tests as moment constraints on the
                  1-year scenarios (VIEWS block - currently empty, so q = p).
  4. Pooling    : minimise KL(q || p) subject to the views -> posterior path weights q.
  5. Frontier   : q-weighted means/covariances; sweep target returns, minimise variance
                  at each, record weights; solve max-Sharpe and draw the CML.
  6. Monte Carlo: replay the same 10,000 paths for the tangency portfolio over 7 years,
                  weighted by q. $300k at t=0, +$150k at the start of year 2.

Run:  .venv/bin/python sector_allocation.py      (outputs land in ./outputs)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import matplotlib.transforms
import yfinance as yf
from arch import arch_model
from scipy.optimize import minimize

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
START, END = "2016-11-01", "2026-11-05"
PERIODS_PER_YEAR = 1             # scenarios are 1-year returns, so views/moments are already annual
MAX_WEIGHT = 0.30                # per-sector cap; long-only
MIN_ASSET_WEIGHT = 0.005         # every ticker in assets.csv holds at least this much
N_FRONTIER = 60
SEED = 7

N_PATHS = 10_000                 # simulated paths = prior scenarios = Monte Carlo paths
CHUNK = 1_000                    # paths simulated at once (bounds memory)
MC_YEARS = 7
TRADING_DAYS = 252
INITIAL_CAPITAL = 300_000
YEAR2_CONTRIBUTION = 150_000     # added at the first day of year 2

# Drift of each sector in the GARCH simulation:
#   "capm"       rf + beta_to_market x EQUITY_RISK_PREMIUM   (no survivorship in the level)
#   "historical" the GARCH fit's constant mean, i.e. the 10y sample mean (biased upward)
DRIFT = "capm"
EQUITY_RISK_PREMIUM = 0.05
MARKET_PROXY = "SPY"             # used only to estimate betas, never held
MAX_PERSISTENCE = 0.995          # cap on GARCH alpha+beta (keeps long-run vol finite)

# Aerospace & defence is carved out of GICS Industrials into its own bucket: the rest
# of Industrials (machinery, electrical equipment, building products) is cyclical and
# AI-capex driven, so it is a poor proxy for a defensive / conflict view.
SUB_SLEEVES = {"LMT": "Aerospace & Defense", "RTX": "Aerospace & Defense"}
MARKET = "Multi-Sector ETF"      # the sleeve that stands in for "the market" in views

# ---------------------------------------------------------------------------
# Views (annualised). Kinds - every one is linear in the path probabilities:
#   ("mean"|"mean>="|"mean<=", s, value)        E[r_s] (=|>=|<=) value
#   ("rel>=", a, b, spread)                       E[r_a - r_b] >= spread
#   ("vol", s, value)                             vol(r_s) == value (needs a pinned mean)
#   ("tail_rel>=", a, b, cond, frac, delta)       in the worst `frac` of `cond`'s prior
#                                                 scenarios, E[r_a - r_b | tail] >= delta
#   ("event>=", {s: +1/-1, ...}, mult)            P(all signs hold) >= mult x prior P
#   ("tail_mean<=", s, frac)                      E[r_s | s's own worst `frac` prior
#                                                 scenarios] stays <= its prior value
#   ("corr>=", a, b)                              corr(a, b) >= prior corr (stage 2 only)
# Tail and event sets are fixed from the prior first; that is what keeps them linear
# (a true CVaR view is not, because the quantile moves as the probabilities move).
#
# Pooling runs in two stages (Meucci's sequential recipe):
#   1. mean, relative, tail and event views from the equal-weight GARCH prior;
#   2. vol (options-implied) and correlation views, with every sector mean pinned at
#      its stage-1 value so second moments are linear, tail/event views re-imposed.
# Views shape the year-1 scenarios AND shift the drift of years 2-7 of the Monte Carlo.
# ---------------------------------------------------------------------------

# AI chain (V5-V7). One thesis, so one joint confidence (AI_CONFIDENCE) rather than
# three stacked ones. V6's Utilities >= Staples leg is dropped: no Utilities sleeve.
AI_VIEWS = [
    # V5 + your standing IT view: IT beats the market by >= 10 pts/yr (about half its
    # 2016-26 margin). That subsumes V5's weaker "IT >= market".
    ("rel>=", "Information Technology", MARKET, 0.10),
    ("rel>=", "Information Technology", "Communication Services", 0.0),   # V5
    ("rel>=", "Industrials", "Materials", 0.0),                           # V6 (buildout)
]
AI_CORR_VIEWS = [
    # V7: if AI drives Industrials (VRT, NVT, FIX...), they fall with IT too - stop the
    # optimiser treating them as diversifiers of the IT bet.
    ("corr>=", "Information Technology", "Industrials"),
]
AI_CONFIDENCE = 1.0   # c in q = c * q_with_AI + (1 - c) * q_without_AI

# Defence and tail views (V8-V10)
TAIL_VIEWS = [
    # V8: in the worst 10% of market scenarios A&D beats the market by >= 5 pts. The
    # GARCH prior gives only ~0.7 pts: LMT/RTX's 0.7 beta is offset by their own crashes
    # (2020 is in the resampled shocks), so this is a real defensive-premium view.
    ("tail_rel>=", "Aerospace & Defense", MARKET, MARKET, 0.10, 0.05),
    # V9: conflict scenario {A&D up, Energy up, market down} 1.5x as likely as in the prior
    ("event>=", {"Aerospace & Defense": +1, "Energy": +1, MARKET: -1}, 1.5),
    # V10: the AI views must not make IT's crash scenarios milder - its own worst-5% mean
    # stays at least as bad as the prior's. Keeps the IT bet from being a free lunch.
    ("tail_mean<=", "Information Technology", 0.05),
]

# V4: options-implied vol per sector. Each sleeve is split into the part its sector
# ETF explains (beta x ETF vol -> replaced with the ETF's implied vol) and its
# stock-specific residual (kept at its historical level - the options don't price it).
USE_IMPLIED_VOL = True
SECTOR_ETF = {   # first ETF with a usable option chain wins
    "Information Technology": ["XLK"], "Communication Services": ["XLC"],
    "Consumer Discretionary": ["XLY"], "Consumer Staples": ["XLP"], "Energy": ["XLE"],
    "Financials": ["XLF"], "Health Care": ["XLV"], "Industrials": ["XLI"],
    "Materials": ["GDX", "XLB"],        # the sleeve is five gold miners, not XLB
    "Real Estate": ["XLRE"], "Multi-Sector ETF": ["SPY"],
    "Aerospace & Defense": ["ITA", "XLI"],
}
IV_EXPIRY_DAYS = (45, 400)       # pool expiries in this window
IV_MONEYNESS = (0.95, 1.05)      # near-the-money strikes only
IV_MIN_QUOTES = 20               # thinner chains (XLRE) give unstable IVs - no view

# Not used, and why:
#   V1/V2 need the factor model's per-name composite scores and screen pass counts,
#         which are not in assets.csv.
#   V3 (sector momentum) - momentum is already 25% of the stock factor model that
#         picked these names; adding it here would count the signal twice.
VIEWS = AI_VIEWS + AI_CORR_VIEWS + TAIL_VIEWS
MIN_ENS_FRACTION = 1 / 3         # warn if views leave fewer effective scenarios than this


# ---------------------------------------------------------------------------
# Step 1 - History: sleeve returns used to fit the scenario generator
# ---------------------------------------------------------------------------
def load_prices(assets: pd.DataFrame) -> pd.DataFrame:
    px = yf.download(assets.yf_ticker.tolist() + ["^IRX", MARKET_PROXY], start=START, end=END,
                     auto_adjust=True, progress=False)["Close"]
    return px


def clean_breaks(px: pd.DataFrame, jump: float = 1.0) -> pd.DataFrame:
    """Drop history before any >100% one-day move. These are listing breaks
    (e.g. CHRD: bankrupt Oasis equity -> new Chord shares), not tradeable returns."""
    px = px.copy()
    r = px.pct_change(fill_method=None)
    for t in r.columns:
        hits = r.index[r[t].abs() > jump]
        if len(hits):
            print(f"  {t}: listing break on {hits[-1].date()}, history truncated")
            px.loc[: hits[-1] - pd.Timedelta(days=1), t] = np.nan
    return px


def build_sleeves(px: pd.DataFrame, assets: pd.DataFrame) -> pd.DataFrame:
    """Daily equal-weight sleeve returns over whichever members are live that day."""
    rets = px.pct_change(fill_method=None)
    sleeves = {s: rets[g.yf_ticker].mean(axis=1, skipna=True)
               for s, g in assets.groupby("sleeve")}
    return pd.DataFrame(sleeves).dropna()


# ---------------------------------------------------------------------------
# V4 - options-implied vol targets
# ---------------------------------------------------------------------------
# Each sleeve's daily return = beta x its sector ETF + residual. The ETF part is what
# sector options price, so its vol is swapped for the ETF's implied vol; the residual
# (stock-specific risk of a 2-13 name basket) keeps its historical vol:
#     sigma_view = sqrt(beta^2 * IV_etf^2 + sigma_resid^2)
# Scaling a whole sleeve by IV / realised would instead double the Staples sleeve's vol
# whenever XLP options are bid, even though most of its risk is COST/EL/MNST/TGT-specific.
def _atm_implied_vol(etf: str):
    tk = yf.Ticker(etf)
    spot = tk.history(period="5d")["Close"].iloc[-1]
    today = pd.Timestamp(END)
    ivs = []
    for exp in tk.options:
        days = (pd.Timestamp(exp) - today).days
        if not IV_EXPIRY_DAYS[0] <= days <= IV_EXPIRY_DAYS[1]:
            continue
        ch = tk.option_chain(exp)
        for df in (ch.calls, ch.puts):
            ok = ((df.strike / spot).between(*IV_MONEYNESS) & (df.bid > 0) & (df.ask > 0)
                  & (df.openInterest > 0) & (df.impliedVolatility > 0.01))
            ivs += df.loc[ok, "impliedVolatility"].tolist()
    return (float(np.median(ivs)), len(ivs)) if len(ivs) >= IV_MIN_QUOTES else (None, len(ivs))


def implied_vol_targets(daily: pd.DataFrame) -> pd.DataFrame:
    etfs = sorted({e for chain in SECTOR_ETF.values() for e in chain})
    etf_px = yf.download(etfs, start=START, end=END, auto_adjust=True, progress=False)["Close"]
    etf_r = etf_px.pct_change(fill_method=None)
    iv_cache, rows = {}, []
    for s in daily.columns:
        for etf in SECTOR_ETF[s]:
            if etf not in iv_cache:
                try:
                    iv_cache[etf] = _atm_implied_vol(etf)
                except Exception as e:          # no chain / network: try the fallback ETF
                    print(f"  {etf}: option chain unavailable ({e.__class__.__name__})")
                    iv_cache[etf] = (None, 0)
            iv, n_quotes = iv_cache[etf]
            if iv is not None:
                break
        if iv is None:
            print(f"  {s}: no implied vol available - no vol view")
            continue
        both = pd.concat([daily[s], etf_r[etf]], axis=1, join="inner").dropna()
        y, x = both.iloc[:, 0], both.iloc[:, 1]
        beta = np.cov(y, x)[0, 1] / x.var()
        resid_vol = (y - beta * x).std() * np.sqrt(TRADING_DAYS)
        rows.append({"sleeve": s, "etf": etf, "etf_iv": iv, "n_quotes": n_quotes,
                     "etf_realised_vol": x.std() * np.sqrt(TRADING_DAYS),
                     "beta_to_etf": beta, "resid_vol": resid_vol,
                     "hist_vol": y.std() * np.sqrt(TRADING_DAYS),
                     "view_vol": np.sqrt(beta ** 2 * iv ** 2 + resid_vol ** 2)})
    return pd.DataFrame(rows).set_index("sleeve")


# ---------------------------------------------------------------------------
# Two-stage entropy pooling (see the VIEWS block for the recipe)
# ---------------------------------------------------------------------------
def _pool_stage(X, p, views, vol_fix=None, label=""):
    A_eq, b_eq, A_in, b_in = views_to_constraints(X, views, vol_fix)
    q, res = entropy_pooling(p, A_eq, b_eq, A_in, b_in)
    if res is not None:
        eq_err = np.abs(A_eq @ q - b_eq).max() if len(b_eq) else 0.0
        in_err = max((A_in @ q - b_in).max(), 0) if len(b_in) else 0.0
        print(f"  {label}: {len(b_eq)} equality + {len(b_in)} inequality constraints, "
              f"converged={res.success}, max eq err={eq_err:.1e}, max ineq violation={in_err:.1e}")
    return q


def view_report(X, p, q, views):
    """Each view's quantity under the prior and the posterior - shows which views bind."""
    def stats(w):
        mu = X.T @ w
        out = []
        for v in views:
            k = v[0]
            if k == "rel>=":
                out.append((f"E[{v[1]} - {v[2]}] >= {v[3]:.0%}", mu[v[1]] - mu[v[2]]))
            elif k == "tail_rel>=":
                t = (X[v[3]] <= X[v[3]].quantile(v[4])).values
                val = (w * t) @ (X[v[1]] - X[v[2]]) / (w * t).sum()
                out.append((f"E[{v[1]} - {v[2]} | worst {v[4]:.0%} {v[3]}] >= {v[5]:.0%}", val))
            elif k == "event>=":
                ev = np.all([(np.sign(X[s]) == sg).values for s, sg in v[1].items()], axis=0)
                desc = ", ".join(f"{s} {'up' if sg > 0 else 'down'}" for s, sg in v[1].items())
                out.append((f"P({desc}) >= {v[2]}x prior", w @ ev))
            elif k == "tail_mean<=":
                t = (X[v[1]] <= X[v[1]].quantile(v[2])).values
                out.append((f"E[{v[1]} | own worst {v[2]:.0%}] <= prior", (w * t) @ X[v[1]] / (w * t).sum()))
            elif k == "corr>=":
                D = X[[v[1], v[2]]] - X[[v[1], v[2]]].T @ w
                c = (D.values * w[:, None]).T @ D.values
                out.append((f"corr({v[1]}, {v[2]}) >= prior", c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])))
            else:
                out.append((str(v), np.nan))
        return out
    pr, po = stats(p), stats(q)
    return pd.DataFrame({"view": [a for a, _ in pr], "prior": [b for _, b in pr],
                         "posterior": [b for _, b in po]}).set_index("view").round(4)


def pool_views(X, p, mean_views, corr_views, vol_targets, label=""):
    """Stage 1 means/tails, then stage 2 vols/correlations with the means pinned."""
    q1 = _pool_stage(X, p, mean_views, label=f"{label} stage 1")
    vol_views = dict(vol_targets) if vol_targets is not None else {}
    if not vol_views and not corr_views:
        return q1
    mu1, cov1 = weighted_moments(X, q1)
    sd1 = pd.Series(np.sqrt(np.diag(cov1)), X.columns)
    # A correlation view needs both vols fixed; sectors without an implied-vol view
    # keep their stage-1 vol.
    for v in corr_views:
        for s in v[1:3]:
            vol_views.setdefault(s, sd1[s])
    stage2 = [("mean", s, mu1[s]) for s in X.columns]
    stage2 += [("vol", s, vol_views[s]) for s in vol_views]
    stage2 += [v for v in mean_views if v[0] in ("tail_rel>=", "event>=", "tail_mean<=")]
    stage2 += list(corr_views)
    return _pool_stage(X, q1, stage2, vol_fix=vol_views, label=f"{label} stage 2")


# ---------------------------------------------------------------------------
# Steps 2-3 - Views as linear constraints on q, solved by entropy pooling
# ---------------------------------------------------------------------------
def views_to_constraints(X: pd.DataFrame, views, vol_fix=None):
    """Every view becomes a row a with a @ q (=|<=) b.  Means are linear in q;
    vol views fix the second moment about the view (or prior) mean, which is the
    standard Meucci linearisation and keeps the problem convex. Tail/event sets are
    taken from X under equal weights - the prior - so they don't move with q.
    corr views need both means pinned ("mean" views) and both vols known (vol_fix)."""
    cols = list(X.columns)
    T = len(X)
    prior_mu = X.mean()
    pinned_mu = {v[1]: v[2] / PERIODS_PER_YEAR for v in views if v[0] == "mean"}
    vol_fix = vol_fix or {}
    A_eq, b_eq, A_in, b_in = [], [], [], []

    for v in views:
        kind = v[0]
        if kind == "tail_rel>=":
            _, a, b, cond, frac, delta = v
            tail = (X[cond] <= X[cond].quantile(frac)).values
            A_in.append(-(tail * (X[a] - X[b] - delta)).values); b_in.append(0.0)
            continue
        if kind == "event>=":
            _, signs, mult = v
            ev = np.all([(np.sign(X[s]) == sg).values for s, sg in signs.items()], axis=0)
            A_in.append(-ev.astype(float)); b_in.append(-mult * ev.mean())
            continue
        if kind == "tail_mean<=":
            _, s, frac = v
            tail = (X[s] <= X[s].quantile(frac)).values
            A_in.append((tail * (X[s] - X[s][tail].mean())).values); b_in.append(0.0)
            continue
        if kind == "corr>=":
            _, a, b = v
            rho = np.corrcoef(X[a], X[b])[0, 1]
            if a not in pinned_mu or b not in pinned_mu or a not in vol_fix or b not in vol_fix:
                raise ValueError(f"corr view {a}/{b} needs pinned means and vols (stage 2)")
            A_in.append(-(X[a] * X[b]).values)
            b_in.append(-(rho * vol_fix[a] * vol_fix[b] + pinned_mu[a] * pinned_mu[b]))
            continue
        if kind == "mean":
            A_eq.append(X[v[1]].values); b_eq.append(v[2] / PERIODS_PER_YEAR)
        elif kind == "mean>=":
            A_in.append(-X[v[1]].values); b_in.append(-v[2] / PERIODS_PER_YEAR)
        elif kind == "mean<=":
            A_in.append(X[v[1]].values); b_in.append(v[2] / PERIODS_PER_YEAR)
        elif kind == "rel>=":
            A_in.append(-(X[v[1]] - X[v[2]]).values); b_in.append(-v[3] / PERIODS_PER_YEAR)
        elif kind == "vol":
            m = pinned_mu.get(v[1], prior_mu[v[1]])
            if any(w[0] in ("mean>=", "mean<=") and w[1] == v[1] for w in views):
                raise ValueError(f"{v[1]}: a vol view needs an equality mean view, not a bound")
            if v[1] not in pinned_mu:   # pin the mean too, else the 2nd moment is ambiguous
                A_eq.append(X[v[1]].values); b_eq.append(m)
            A_eq.append(((X[v[1]] - m) ** 2).values); b_eq.append(v[2] ** 2 / PERIODS_PER_YEAR)
        else:
            raise ValueError(f"unknown view kind {kind}")
        assert all(s in cols for s in v[1:3] if isinstance(s, str)), v

    to_arr = lambda a: np.array(a) if a else np.zeros((0, T))
    return to_arr(A_eq), np.array(b_eq), to_arr(A_in), np.array(b_in)


def entropy_pooling(p, A_eq, b_eq, A_in, b_in):
    """min_q sum q log(q/p)  s.t.  A_eq q = b_eq,  A_in q <= b_in,  sum q = 1.
    Solved in the dual, one variable per view instead of one per scenario:
        q(l, v) ∝ p * exp(-A_in' l - A_eq' v),   l >= 0
        max  -log Z(l, v) - l'b_in - v'b_eq
    Rows are standardised first so weekly-return-sized constraints don't leave the
    optimiser with vanishing gradients, and Z is computed with log-sum-exp."""
    if len(b_in) + len(b_eq) == 0:
        return p.copy(), None
    n_in = len(b_in)
    A = np.vstack([A_in, A_eq]) if n_in else A_eq
    b = np.concatenate([b_in, b_eq])
    scale = A.std(axis=1, keepdims=True)
    A, b = A / scale, b / scale.ravel()
    log_p = np.log(p)

    def q_of(x):
        z = log_p - A.T @ x
        z -= z.max()
        w = np.exp(z)
        return w / w.sum(), z

    def neg_dual(x):
        q, z = q_of(x)
        log_Z = np.log(np.exp(z).sum()) + (log_p - A.T @ x).max()
        G = -log_Z - x @ b
        return -G, -(A @ q - b)

    bounds = [(0, None)] * n_in + [(None, None)] * len(b_eq)
    res = minimize(neg_dual, np.zeros(len(b)), jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 50_000, "ftol": 1e-16, "gtol": 1e-10})
    return q_of(res.x)[0], res


# ---------------------------------------------------------------------------
# Step 4 - Probability-weighted moments
# ---------------------------------------------------------------------------
def weighted_moments(X: pd.DataFrame, q):
    mu = X.values.T @ q
    D = X.values - mu
    cov = (D * q[:, None]).T @ D
    mu_a = pd.Series(mu * PERIODS_PER_YEAR, X.columns)
    cov_a = pd.DataFrame(cov * PERIODS_PER_YEAR, X.columns, X.columns)
    return mu_a, cov_a


def to_corr(cov):
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)


# ---------------------------------------------------------------------------
# Step 5 - Efficient frontier sweep + tangency portfolio
# ---------------------------------------------------------------------------
def sleeve_bounds(assets: pd.DataFrame, sleeves):
    """Per-sleeve (lo, hi). Tickers are equal-weighted inside a sleeve, so a per-ticker
    floor of MIN_ASSET_WEIGHT becomes a sleeve floor of MIN_ASSET_WEIGHT x member count."""
    counts = assets.groupby("sleeve").size()
    bounds = [(MIN_ASSET_WEIGHT * counts[s], MAX_WEIGHT) for s in sleeves]
    lo = sum(b[0] for b in bounds)
    assert lo <= 1 <= MAX_WEIGHT * len(sleeves), "weight bounds are infeasible"
    assert all(l <= h for l, h in bounds), "a sleeve's ticker floor exceeds the sector cap"
    return bounds


def feasible_start(bounds, rng=None):
    """Floors plus the leftover budget spread (evenly, or randomly) up to each cap."""
    lo, hi = np.array(bounds).T
    w = lo.copy()
    share = np.ones(len(w)) if rng is None else rng.dirichlet(np.ones(len(w)))
    while 1 - w.sum() > 1e-12:
        room = hi - w
        add = np.minimum(room, (1 - w.sum()) * share * (room > 0) / (share * (room > 0)).sum())
        w += add
    return w


def min_var_for_target(mu, cov, target, w0, bounds):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1},
            {"type": "eq", "fun": lambda w: w @ mu - target}]
    res = minimize(lambda w: w @ cov @ w, w0, jac=lambda w: 2 * cov @ w,
                   bounds=bounds, constraints=cons, method="SLSQP",
                   options={"maxiter": 1000, "ftol": 1e-12})
    return res.x if res.success else None


def max_sharpe(mu, cov, rf, bounds):
    starts = [feasible_start(bounds)] + [feasible_start(bounds, np.random.default_rng(i)) for i in range(15)]
    best = None
    for w0 in starts:
        res = minimize(lambda w: -(w @ mu - rf) / np.sqrt(w @ cov @ w), w0, bounds=bounds,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                       method="SLSQP", options={"maxiter": 1000, "ftol": 1e-12})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    return best.x


def frontier(mu, cov, bounds):
    """Feasible return range under the bounds: from the min-variance portfolio's return
    up to the highest return reachable (floors everywhere, then fill the best sleeves)."""
    n = len(mu)
    w_mv = minimize(lambda w: w @ cov @ w, feasible_start(bounds), bounds=bounds,
                    constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                    method="SLSQP").x
    lo, hi = np.array(bounds).T
    w_hi = lo.copy()
    for i in np.argsort(-np.asarray(mu)):
        w_hi[i] += min(hi[i] - lo[i], 1 - w_hi.sum())
    targets = np.linspace(w_mv @ mu, w_hi @ mu - 1e-6, N_FRONTIER)
    rows, w_prev = [], w_mv
    for t in targets:
        w = min_var_for_target(mu, cov, t, w_prev, bounds)
        if w is None:
            continue
        w_prev = w
        rows.append({"ret": w @ mu, "vol": np.sqrt(w @ cov @ w), **dict(zip(mu.index, w))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 2 - GARCH scenario generator (filtered historical simulation)
# ---------------------------------------------------------------------------
def fit_sector_garch(daily: pd.DataFrame, market: pd.Series, rf: float):
    """One GARCH(1,1)-t per sector. Returns everything the simulator needs:
    daily GARCH params, the next-day variance/shock to start from (so year 1 begins in
    today's vol regime), the joint matrix of standardised residuals to resample, and the
    per-sector daily drift."""
    sleeves = list(daily.columns)
    params, resid_std, sig2_next, rows = {}, {}, {}, []
    m = market.reindex(daily.index).fillna(0.0)
    for s_ in sleeves:
        fit = arch_model(daily[s_] * 100, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
        p = fit.params
        om, al, be = p["omega"] / 1e4, p["alpha[1]"], p["beta[1]"]
        sd = fit.conditional_volatility / 100
        eps = fit.resid / 100
        resid_std[s_] = eps / sd
        sig2_next[s_] = om + al * eps.iloc[-1] ** 2 + be * sd.iloc[-1] ** 2
        fitted_persistence = al + be
        fitted_lr_vol = np.sqrt(om / max(1 - al - be, 1e-6) * TRADING_DAYS)

        # Variance targeting: long-run variance := realised sample variance. A raw fit
        # with persistence ~1 (Multi-Sector ETF fits 1.000) has no finite long-run level
        # and its simulated vol wanders upward; and even stable fits overshoot realised
        # vol. alpha/beta keep their ratio (the clustering shape), capped in total.
        if al + be > MAX_PERSISTENCE:
            al, be = al * MAX_PERSISTENCE / (al + be), be * MAX_PERSISTENCE / (al + be)
        om = daily[s_].var() * (1 - al - be)
        params[s_] = (om, al, be)
        # GARCH's own year-1 vol forecast: E[sig2_t] decays from today's level to the
        # long-run level at rate alpha+beta. Implied-vol views are scaled against this.
        lr = om / (1 - al - be)
        e_sig2 = lr + (al + be) ** np.arange(TRADING_DAYS) * (sig2_next[s_] - lr)
        garch_1y_vol = np.sqrt(e_sig2.mean() * TRADING_DAYS)

        beta_mkt = np.cov(daily[s_], m)[0, 1] / m.var()
        hist_mu = p["mu"] / 100 * TRADING_DAYS
        capm_mu = rf + beta_mkt * EQUITY_RISK_PREMIUM
        rows.append({"sleeve": s_, "alpha": al, "beta": be, "persistence": al + be,
                     "fitted_persistence": fitted_persistence, "nu": p["nu"],
                     "fitted_long_run_vol": fitted_lr_vol,
                     "long_run_vol": np.sqrt(om / (1 - al - be) * TRADING_DAYS),
                     "current_vol": np.sqrt(sig2_next[s_] * TRADING_DAYS),
                     "garch_1y_vol": garch_1y_vol,
                     "market_beta": beta_mkt, "hist_mu": hist_mu, "capm_mu": capm_mu})
    info = pd.DataFrame(rows).set_index("sleeve")

    Z = pd.DataFrame(resid_std).dropna()
    Z = (Z - Z.mean()) / Z.std()                     # exact zero-mean / unit-variance shocks
    ann_mu = info["capm_mu"] if DRIFT == "capm" else info["hist_mu"]
    model = {
        "omega": np.array([params[s_][0] for s_ in sleeves]),
        "alpha": np.array([params[s_][1] for s_ in sleeves]),
        "beta":  np.array([params[s_][2] for s_ in sleeves]),
        "sig2_0": np.array([sig2_next[s_] for s_ in sleeves]),
        "Z": Z[sleeves].values,
        "mu_d": ann_mu[sleeves].values / TRADING_DAYS,
    }
    calibrate_correlation(model, np.corrcoef(daily[sleeves].values.T))
    return model, info


# ---------------------------------------------------------------------------
# Correlation calibration
# ---------------------------------------------------------------------------
# Standardising each sector by its *own* GARCH sigma strips out the common volatility
# regimes (2020, 2022: everything volatile at once) that drive real co-movement, and
# per-sector variance paths only partly rebuild them. Left alone, simulated sector
# correlations come out ~30% below history, overstating diversification. Fix: linearly
# recolour the shock rows (keeps each day's joint shape and fat tails) with a matrix
# tuned until the simulated 1-year correlations match realised daily correlations.
def _nearest_corr(C):
    vals, vecs = np.linalg.eigh((C + C.T) / 2)
    C = vecs @ np.diag(np.maximum(vals, 1e-6)) @ vecs.T
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def _recolour(Z, C_new):
    Lz = np.linalg.cholesky(np.corrcoef(Z.T))
    return Z @ np.linalg.inv(Lz).T @ np.linalg.cholesky(C_new).T


def calibrate_correlation(model, target, iters=8, n=4_000, step=0.6):
    """Damped fixed-point iteration; keeps whichever recolouring got closest."""
    Z0 = model["Z"]
    k = len(target)
    iu = np.triu_indices(k, 1)
    C_adj, best = target.copy(), (np.inf, None)
    for it in range(iters):
        Z = _recolour(Z0, C_adj)
        model["Z"] = Z
        R = np.zeros((n, k))
        for r in simulate_days(model, n, TRADING_DAYS, chunk_id=10_000 + it):
            R += np.log1p(r)
        err = target - np.corrcoef(np.expm1(R).T)
        max_err = np.abs(err[iu]).max()
        if max_err < best[0]:
            best = (max_err, Z)
        if max_err < 0.03:
            break
        A = np.clip(C_adj + step * err, -0.99, 0.99)
        np.fill_diagonal(A, 1.0)
        C_adj = _nearest_corr(A)
    model["Z"] = best[1]
    print(f"  correlation calibration: max |sim - realised| = {best[0]:.3f} after {it + 1} rounds")


def simulate_days(model, n, days, chunk_id):
    """Yield one (n x sectors) array of simple daily returns per simulated day.
    Each day draws a whole historical row of standardised shocks (so the 11 sectors'
    shocks keep their real joint behaviour), scales it by each sector's GARCH sigma, and
    feeds the shock back into the variance recursion. Seeding by chunk makes the stream
    reproducible, so the scenario pass and the portfolio pass see identical paths."""
    rng = np.random.default_rng([SEED, chunk_id])
    om, al, be, Z = model["omega"], model["alpha"], model["beta"], model["Z"]
    mu_early, mu_late = model["mu_d"], model.get("mu_d_late", model["mu_d"])
    sig2 = np.tile(model["sig2_0"], (n, 1))
    for t in range(days):
        mu_d = mu_early if t < TRADING_DAYS else mu_late
        eps = np.sqrt(sig2) * Z[rng.integers(0, len(Z), n)]
        yield np.maximum(mu_d + eps, -0.99)
        sig2 = om + al * eps ** 2 + be * sig2


def chunks():
    for c, start in enumerate(range(0, N_PATHS, CHUNK)):
        yield c, min(CHUNK, N_PATHS - start)


def year1_scenarios(model, sleeves):
    """Prior scenarios: compounded year-1 return of every sector on every path."""
    out = []
    for c, n in chunks():
        log_g = np.zeros((n, len(sleeves)))
        for r in simulate_days(model, n, TRADING_DAYS, c):
            log_g += np.log1p(r)
        out.append(np.expm1(log_g))
    return pd.DataFrame(np.vstack(out), columns=sleeves)


def portfolio_paths(model, w):
    """Replay the same paths for a daily-rebalanced portfolio w; returns (days+1, N) values."""
    steps = MC_YEARS * TRADING_DAYS
    values = np.empty((steps + 1, N_PATHS))
    col = 0
    for c, n in chunks():
        v = np.full(n, float(INITIAL_CAPITAL))
        values[0, col:col + n] = v
        for t, r in enumerate(simulate_days(model, n, steps, c)):
            if t == TRADING_DAYS:          # first trading day of year 2
                v = v + YEAR2_CONTRIBUTION
            v = v * (1 + r @ w)
            values[t + 1, col:col + n] = v
        col += n
    return values


def weighted_percentiles(values, q, ps):
    """Percentiles across paths (axis 1) when paths carry posterior probabilities q."""
    out = np.empty((len(ps), values.shape[0]))
    targets = np.asarray(ps) / 100
    for i, row in enumerate(values):
        order = np.argsort(row)
        cw = np.cumsum(q[order])
        out[:, i] = row[order][np.minimum(np.searchsorted(cw, targets), len(row) - 1)]
    return out


# ---------------------------------------------------------------------------
# Plot styling (reference palette, light mode)
# ---------------------------------------------------------------------------
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER = "#b9b8b2"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False,
})
pct = mtick.PercentFormatter(1.0, decimals=0)
usd = mtick.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M" if x >= 1e6 else f"${x/1e3:.0f}k")


def _declutter(fig, ax, anns, avoid=()):
    """Push sector labels down until none overlaps another label or a key marker.
    Works in display pixels, so it holds whatever the axis ranges turn out to be."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    taken = [ax.transData.transform(pt) for pt in avoid]
    taken = [matplotlib.transforms.Bbox.from_extents(x - 9, y - 9, x + 9, y + 9) for x, y in taken]
    to_pts = 72 / fig.dpi
    for ann in anns:
        for _ in range(12):
            bb = ann.get_window_extent(r).expanded(1.02, 1.1)
            if not any(bb.overlaps(t) for t in taken):
                break
            x0, y0 = ann.xyann
            ann.xyann = (x0, y0 - bb.height * to_pts)
        taken.append(ann.get_window_extent(r))


def plot_frontier(front_prior, front_post, mu, cov, w_tan, rf, mu_prior, cov_prior):
    sv = np.sqrt(np.diag(cov))
    t_ret, t_vol = w_tan @ mu, np.sqrt(w_tan @ cov @ w_tan)
    sharpe = (t_ret - rf) / t_vol
    x_max = max(sv.max(), front_post.vol.max()) * 1.12

    # Main chart: posterior frontier, CML and tangency
    fig, ax = plt.subplots(figsize=(11, 7))
    x = np.linspace(0, x_max, 50)
    ax.plot(x, rf + sharpe * x, color=SERIES[1], lw=2,
            label=f"Capital market line (Sharpe {sharpe:.2f})")
    ax.plot(front_post.vol, front_post.ret, color=SERIES[0], lw=2.4,
            label="Efficient frontier (entropy-pooled posterior)" if VIEWS else "Efficient frontier (GARCH prior, no views)")
    ax.scatter([0], [rf], s=60, color=INK2, zorder=5)
    ax.annotate(f"Risk-free {rf:.2%}", (0, rf), xytext=(8, -14), textcoords="offset points",
                color=INK2, fontsize=9)
    ax.scatter([t_vol], [t_ret], s=260, marker="*", color=SERIES[1], edgecolor="#fcfcfb",
               linewidth=1.5, zorder=6, label="Max-Sharpe tangency portfolio")
    ax.annotate(f"Tangency: {t_ret:.1%} return, {t_vol:.1%} vol",
                (t_vol, t_ret), xytext=(-30, 60), textcoords="offset points", ha="right",
                fontsize=10, fontweight="bold", color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.scatter(sv, mu, s=36, color=INK2, zorder=4, alpha=0.8, label="Individual sectors")
    anns = [ax.annotate(name, (xx, yy), xytext=(6, 3), textcoords="offset points",
                        fontsize=8, color=INK2)
            for name, xx, yy in sorted(zip(mu.index, sv, mu), key=lambda t: -t[2])]
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, max(mu.max(), front_post.ret.max()) * 1.45)
    _declutter(fig, ax, anns, avoid=[(t_vol, t_ret)])
    ax.xaxis.set_major_locator(mtick.MultipleLocator(0.05))
    ax.yaxis.set_major_locator(mtick.MaxNLocator(10, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(pct); ax.yaxis.set_major_formatter(pct)
    ax.set_xlabel("Annualised volatility"); ax.set_ylabel("Annualised expected return")
    ax.set_title("Efficient frontier & capital market line"
                 + (" - entropy-pooled sector views" if VIEWS else " - GARCH scenarios, no views"))
    ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "efficient_frontier.png", dpi=160); plt.close(fig)

    # Comparison: how far the views moved the frontier from raw history (only meaningful with views)
    if not VIEWS:
        (OUT / "prior_vs_posterior.png").unlink(missing_ok=True)
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(front_prior.vol, front_prior.ret, color=MUTED, lw=2, ls="--",
            label="Prior (GARCH scenarios, equal path weights)")
    ax.plot(front_post.vol, front_post.ret, color=SERIES[0], lw=2.4, label="Posterior (with views)")
    svp = np.sqrt(np.diag(cov_prior))
    anns = []
    for name, x0, y0, x1, y1 in zip(mu.index, svp, mu_prior, sv, mu):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color=GRID, lw=1))
        ax.scatter([x1], [y1], s=24, color=SERIES[0], zorder=4)
        ax.scatter([x0], [y0], s=24, color=MUTED, zorder=4)
        anns.append(ax.annotate(name, (x1, y1), xytext=(6, 3), textcoords="offset points",
                                fontsize=8, color=INK2))
    ax.xaxis.set_major_formatter(pct); ax.yaxis.set_major_formatter(pct)
    ax.yaxis.set_major_locator(mtick.MultipleLocator(0.05))
    ax.set_xlabel("Annualised volatility"); ax.set_ylabel("Annualised expected return")
    ax.set_title("Prior vs posterior - how the views reshape each sleeve")
    ax.legend(loc="upper left")
    _declutter(fig, ax, sorted(anns, key=lambda a: -a.xy[1]))
    fig.tight_layout(); fig.savefig(OUT / "prior_vs_posterior.png", dpi=160); plt.close(fig)


def plot_weights(w_tan, front_post, sleeves):
    # Tangency weights: one measure, one colour
    s = pd.Series(w_tan, sleeves).sort_values()
    s = s[s > 1e-4]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(s) + 1.5))
    ax.barh(s.index, s.values, color=SERIES[0], height=0.6)
    for i, v in enumerate(s.values):
        ax.text(v + 0.004, i, f"{v:.1%}", va="center", fontsize=9, color=INK)
    ax.xaxis.set_major_formatter(pct); ax.grid(axis="y", visible=False)
    ax.set_title("Max-Sharpe sector weights")
    fig.tight_layout(); fig.savefig(OUT / "tangency_weights.png", dpi=160); plt.close(fig)

    # Weights along the frontier: top 7 sleeves by peak weight, rest folded into "Other"
    W = front_post[sleeves]
    top = W.max().sort_values(ascending=False).index[:7]
    stack = W[top].copy(); stack["Other"] = W.drop(columns=top).sum(axis=1)
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.stackplot(front_post.vol, stack.T.values, labels=stack.columns,
                 colors=SERIES[:len(top)] + [OTHER], edgecolor="#fcfcfb", linewidth=0.6)
    ax.xaxis.set_major_formatter(pct); ax.yaxis.set_major_formatter(pct)
    ax.set_xlabel("Portfolio volatility along the frontier"); ax.set_ylabel("Weight")
    ax.set_title("Sector composition along the efficient frontier")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0)); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(OUT / "frontier_weights.png", dpi=160); plt.close(fig)


def plot_monte_carlo(values, q):
    years = np.arange(values.shape[0]) / TRADING_DAYS
    qs = weighted_percentiles(values, q, [5, 25, 50, 75, 95])
    contributed = np.where(years < 1, INITIAL_CAPITAL, INITIAL_CAPITAL + YEAR2_CONTRIBUTION)

    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.fill_between(years, qs[0], qs[4], color=SERIES[0], alpha=0.15, lw=0, label="5th-95th percentile")
    ax.fill_between(years, qs[1], qs[3], color=SERIES[0], alpha=0.30, lw=0, label="25th-75th percentile")
    ax.plot(years, qs[2], color=SERIES[0], lw=2.2, label="Median")
    ax.plot(years, contributed, color=INK2, lw=1.5, ls="--", label="Capital contributed")
    for lbl, val in zip(["5th", "50th", "95th"], [qs[0, -1], qs[2, -1], qs[4, -1]]):
        ax.annotate(f"{lbl}: ${val/1e6:.2f}M", (years[-1], val), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.axvline(1, color=MUTED, lw=1, ls=":")
    ax.annotate("+$150k", (1, contributed[-1]), xytext=(4, 40), textcoords="offset points",
                fontsize=9, color=INK2)
    ax.yaxis.set_major_formatter(usd); ax.set_xlim(0, MC_YEARS + 0.9)
    ax.set_xlabel("Years"); ax.set_ylabel("Portfolio value")
    ax.set_title(f"GARCH Monte Carlo of max-Sharpe portfolio - {N_PATHS:,} paths, {MC_YEARS} years")
    ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "monte_carlo_fan.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    term = values[-1]
    hi = np.percentile(term, 99)
    ax.hist(term, bins=80, range=(0, hi), weights=q * len(q), color=SERIES[0], edgecolor="#fcfcfb", linewidth=0.5)
    for p, ls in [(5, ":"), (50, "-"), (95, ":")]:
        v = weighted_percentiles(term[None, :], q, [p])[0, 0]
        ax.axvline(v, color=INK, lw=1.2, ls=ls)
        ax.annotate(f"P{p} ${v/1e6:.2f}M", (v, ax.get_ylim()[1] * 0.92), xytext=(4, 0),
                    textcoords="offset points", fontsize=9)
    ax.axvline(INITIAL_CAPITAL + YEAR2_CONTRIBUTION, color=SERIES[7], lw=1.5, ls="--")
    ax.annotate("$450k contributed", (INITIAL_CAPITAL + YEAR2_CONTRIBUTION, ax.get_ylim()[1] * 0.75),
                xytext=(4, 0), textcoords="offset points", fontsize=9, color=INK2)
    ax.xaxis.set_major_formatter(usd); ax.grid(axis="x", visible=False)
    ax.set_xlabel(f"Portfolio value after {MC_YEARS} years (top 1% not shown)"); ax.set_ylabel("Paths")
    ax.set_title("Terminal value distribution")
    fig.tight_layout(); fig.savefig(OUT / "monte_carlo_terminal.png", dpi=160); plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    assets = pd.read_csv(ROOT / "assets.csv")
    assets["sleeve"] = assets.ticker.map(SUB_SLEEVES).fillna(assets.sleeve)

    print("Step 1  history")
    raw = load_prices(assets)
    rf = raw["^IRX"].dropna().iloc[-1] / 100
    market = raw[MARKET_PROXY].pct_change(fill_method=None)
    px = clean_breaks(raw.drop(columns=["^IRX", MARKET_PROXY]))
    daily = build_sleeves(px, assets)
    sleeves = list(daily.columns)
    print(f"  {len(daily)} trading days, {daily.index[0].date()} -> {daily.index[-1].date()}, rf={rf:.2%}")

    print(f"Step 2  GARCH prior scenarios (drift={DRIFT})")
    model, info = fit_sector_garch(daily, market, rf)
    print(info.round(3).to_string())
    info.to_csv(OUT / "garch_fits.csv")
    X = year1_scenarios(model, sleeves)
    N = len(X)
    p = np.full(N, 1 / N)
    print(f"  {N:,} one-year scenarios from {N:,} simulated {MC_YEARS}-year paths")

    mu_prior, cov_prior = weighted_moments(X, p)
    prior_vol = pd.Series(np.sqrt(np.diag(cov_prior)), sleeves)

    vol_targets, ivt = None, None
    if USE_IMPLIED_VOL:
        print("Step 3a  options-implied vol views (V4)")
        ivt = implied_vol_targets(daily)
        # Swap GARCH's year-1 vol forecast for the options-implied one, in the units of
        # the scenarios (vol of compounded 1-year returns).
        ivt["garch_1y_vol"] = info.loc[ivt.index, "garch_1y_vol"]
        ivt["prior_1y_vol"] = prior_vol[ivt.index]
        ivt["target_1y_vol"] = ivt.prior_1y_vol * ivt.view_vol / ivt.garch_1y_vol
        print(ivt.round(3).to_string())
        ivt.to_csv(OUT / "implied_vol_views.csv")
        vol_targets = ivt["target_1y_vol"].to_dict()

    print("Steps 3-4  entropy pooling")
    q_ai = pool_views(X, p, AI_VIEWS + TAIL_VIEWS, AI_CORR_VIEWS, vol_targets, "all views")
    if AI_CONFIDENCE < 1:
        q_no = pool_views(X, p, TAIL_VIEWS, [], vol_targets, "without AI views")
        q = AI_CONFIDENCE * q_ai + (1 - AI_CONFIDENCE) * q_no
        print(f"  AI views blended at confidence {AI_CONFIDENCE:.0%}")
    else:
        q = q_ai
    if VIEWS or vol_targets:
        kl = float(q @ np.log(q / p))
        ens = float(np.exp(-q @ np.log(q)))  # effective number of scenarios
        print(f"  KL={kl:.4f}  effective scenarios={ens:,.0f}/{N:,} ({ens / N:.0%})")
        if ens < MIN_ENS_FRACTION * N:
            print(f"  WARNING: views overpower the data (ENS below {MIN_ENS_FRACTION:.0%} of J) "
                  "- loosen them or lower AI_CONFIDENCE")
        check = view_report(X, p, q, VIEWS)
        print(check.to_string())
        check.to_csv(OUT / "view_check.csv")

    mu_post, cov_post = weighted_moments(X, q)
    metrics = pd.DataFrame({
        "hist_mean_daily_x252": daily.mean() * TRADING_DAYS,
        "hist_vol": daily.std() * np.sqrt(TRADING_DAYS),
        "prior_ret": mu_prior, "prior_vol": np.sqrt(np.diag(cov_prior)),
        "post_ret": mu_post, "post_vol": np.sqrt(np.diag(cov_post)),
    })
    if ivt is not None:
        metrics["implied_vol_target"] = ivt["target_1y_vol"]
    print(metrics.round(4).to_string())
    metrics.to_csv(OUT / "sleeve_metrics.csv")
    pd.DataFrame(to_corr(cov_post.values), sleeves, sleeves).round(3).to_csv(OUT / "posterior_correlation.csv")
    pd.DataFrame(to_corr(cov_prior.values), sleeves, sleeves).round(3).to_csv(OUT / "prior_correlation.csv")
    pd.DataFrame(np.corrcoef(daily.values.T), sleeves, sleeves).round(3).to_csv(OUT / "historical_correlation.csv")
    pd.Series(q, name="posterior_prob").rename_axis("path").to_csv(OUT / "scenario_probabilities.csv")

    print("Step 5  frontier + tangency")
    mu, cov = mu_post.values, cov_post.values
    bounds = sleeve_bounds(assets, sleeves)
    front_post = frontier(mu_post, cov, bounds)
    front_prior = frontier(mu_prior, cov_prior.values, bounds)
    front_post.to_csv(OUT / "frontier_posterior.csv", index=False)
    w_tan = max_sharpe(mu, cov, rf, bounds)
    t_ret, t_vol = w_tan @ mu, np.sqrt(w_tan @ cov @ w_tan)
    sharpe = (t_ret - rf) / t_vol
    best_frontier_sharpe = ((front_post.ret - rf) / front_post.vol).max()
    print(f"  tangency: ret={t_ret:.2%} vol={t_vol:.2%} Sharpe={sharpe:.3f}"
          f"  (best frontier grid point Sharpe={best_frontier_sharpe:.3f})")
    w_series = pd.Series(w_tan, sleeves, name="weight").sort_values(ascending=False)
    print(w_series[w_series > 1e-4].map("{:.2%}".format).to_string())
    w_series.to_csv(OUT / "tangency_weights.csv")
    tick = assets[["ticker", "name", "sleeve"]].copy()
    tick["weight"] = tick.sleeve.map(w_series) / tick.sleeve.map(assets.sleeve.value_counts())
    tick.sort_values("weight", ascending=False).to_csv(OUT / "tangency_ticker_weights.csv", index=False)
    print(f"  ticker weights: min={tick.weight.min():.3%}  max={tick.weight.max():.3%}  sum={tick.weight.sum():.4f}")

    plot_frontier(front_prior, front_post, mu_post, cov, w_tan, rf, mu_prior, cov_prior)
    plot_weights(w_tan, front_post, sleeves)

    print("Step 6  Monte Carlo on the same GARCH paths")
    # Year 1 already reflects the views through the path weights q. For years 2-7 the
    # views would otherwise vanish (paths revert to CAPM drift), so shift each sector's
    # drift by how far pooling moved its expected return.
    shift = (mu_post - mu_prior)[sleeves].values
    model["mu_d_late"] = model["mu_d"] + shift / TRADING_DAYS
    if VIEWS:
        print("  drift shift for years 2-7: " + ", ".join(
            f"{s_} {d:+.1%}" for s_, d in zip(sleeves, shift) if abs(d) > 0.0005))
    values = portfolio_paths(model, w_tan)
    plot_monte_carlo(values, q)

    year_idx = [y * TRADING_DAYS for y in range(1, MC_YEARS + 1)]
    pcts = (5, 25, 50, 75, 95)
    summary = pd.DataFrame(weighted_percentiles(values[year_idx], q, pcts).T,
                           index=[f"Year {y}" for y in range(1, MC_YEARS + 1)],
                           columns=[f"P{p_}" for p_ in pcts])
    summary["Mean"] = values[year_idx] @ q
    summary.round(0).to_csv(OUT / "monte_carlo_summary.csv")
    term = values[-1]
    contributed = INITIAL_CAPITAL + YEAR2_CONTRIBUTION
    running_max = np.maximum.accumulate(values, axis=0)
    mdd = ((values - running_max) / running_max).min(axis=0)
    yr_ret = values[year_idx[0]] / INITIAL_CAPITAL - 1
    print((summary / 1e3).round(0).astype(int).to_string(), "  ($k)")
    print(f"  year-1 portfolio return: mean={yr_ret @ q:.1%}  vol={np.sqrt(((yr_ret - yr_ret @ q) ** 2) @ q):.1%}")
    print(f"  P(terminal < $450k contributed) = {q[term < contributed].sum():.1%}")
    print(f"  P(terminal > $1M)               = {q[term > 1e6].sum():.1%}")
    mdd_p = weighted_percentiles(mdd[None, :], q, [5, 50])[:, 0]
    print(f"  median max drawdown             = {mdd_p[1]:.1%}   P5 = {mdd_p[0]:.1%}")


if __name__ == "__main__":
    main()
