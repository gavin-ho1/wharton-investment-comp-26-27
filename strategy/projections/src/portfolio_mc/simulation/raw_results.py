"""Per-path Monte Carlo results saved so figures can be made later without this codebase."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

FIELDS = {
    "wealth": "portfolio value in dollars at month 0..T (month 0 = initial wealth; later months "
              "after that month's return, costs and contribution); shape (paths, T + 1)",
    "monthly_twr": "monthly time-weighted return of the portfolio (deposits excluded, fees and "
                   "trading costs included); shape (paths, T)",
    "terminal_wealth": "dollars at the horizon, after any terminal liquidation cost; shape (paths,)",
    "max_drawdown": "largest peak-to-trough fall of the time-weighted index, as a positive "
                    "fraction; shape (paths,)",
    "cagr": "annualized time-weighted return over the horizon; shape (paths,)",
    "crossed_target": "True if wealth reached target_wealth at any month end; shape (paths,)",
    "costs": "total trading costs paid, dollars; shape (paths,)",
    "turnover": "total traded notional divided by average wealth; shape (paths,)",
    "mean_equity_weight": "time-average weight in the risky basket; shape (paths,)",
    "risk_off_fraction": "fraction of months the geometry signal was risk-off; shape (paths,)",
    "rebalances": "number of rebalances after the initial purchase; shape (paths,)",
}


def save_raw_results(directory, stem: str, cases: dict[str, dict[str, np.ndarray]], meta: dict) -> Path:
    """Write `cases` ({case: {field: array}}) to <directory>/<stem>.npz plus a JSON key."""
    directory = Path(directory)
    arrays, key = {}, {}
    n_paths = None
    for case, fields in cases.items():
        if "/" in case:
            raise ValueError(f"case name may not contain '/': {case!r}")
        unknown = set(fields) - set(FIELDS)
        if unknown:
            raise ValueError(f"unknown raw-result field(s) for case {case!r}: {sorted(unknown)}")
        for field, value in fields.items():
            value = np.asarray(value)
            if n_paths is None:
                n_paths = value.shape[0]
            if value.shape[0] != n_paths:
                raise ValueError(f"{case}/{field} has {value.shape[0]} paths, expected {n_paths}")
            name = f"{case}/{field}"
            arrays[name] = value
            key[name] = {"shape": list(value.shape), "dtype": str(value.dtype), "description": FIELDS[field]}
    npz, tmp = directory / f"{stem}.npz", directory / f"{stem}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, npz)
    doc = {"file": npz.name, "paths": n_paths, "cases": list(cases), "arrays": key, "meta": meta,
           "load_example": f"z = numpy.load('{npz.name}'); z['{next(iter(arrays))}']"}
    from portfolio_mc.provenance import atomic_json
    atomic_json(directory / f"{stem}.json", json.loads(json.dumps(doc, default=str)))
    print(f"RAW RESULTS {npz} ({npz.stat().st_size / 1e6:.1f} MB, {len(arrays)} arrays, {n_paths} paths)", flush=True)
    return npz
