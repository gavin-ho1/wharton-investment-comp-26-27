"""Per-path wealth at chosen months (e.g. the 2031 communication date) from the geometry
forecast.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from portfolio_mc.research import forecast_rebalance as old
from portfolio_mc.research.geometry_forecast import load
from portfolio_mc.simulation.engine import model_rng
from portfolio_regime.geometry import simulate_overlay

KEYS = {'forecast_config', 'checkpoint_months', 'verify_against', 'output_file'}


def main():
    ap = argparse.ArgumentParser(description=__doc__);ap.add_argument('--config', type=Path, required=True)
    path = ap.parse_args().config.resolve();cfg = yaml.safe_load(path.read_text())
    if set(cfg) != KEYS:raise ValueError('CONFIG missing=' + str(sorted(KEYS - set(cfg))) + ' unknown=' + str(sorted(set(cfg) - KEYS)))
    print('CHECKPOINT CONFIG SOURCE:', path);print(yaml.safe_dump(cfg, sort_keys=False), flush=True)
    root = path.parent.parent
    ctx, fc, hist, seed, matrix, weights, benchmark, extra = load(root / cfg['forecast_config'])
    if any(not 1 <= m <= fc['horizon_months'] for m in cfg['checkpoint_months']):raise ValueError('Checkpoint outside horizon')
    if len(fc['models']) != 1:raise ValueError('Run one model per checkpoint export')
    model_name = fc['models'][0]
    means = old.mean_fit(ctx, ctx.data, ctx.rf, ctx.rf_current)
    model = old.risk_fit(ctx, model_name, ctx.data, 'geometry_' + model_name)
    if model_name == 'bates':old.bates_domain(ctx, model)
    delta, _ = model.reconciliation_delta(means.gross, model_rng(fc['seed'], model_name, 700))
    initial_off = json.loads((ctx.out / 'provenance.json').read_text())['initial_risk_off']
    parts = []
    for batch, begin in enumerate(range(0, fc['paths'], fc['batch_size'])):
        n = min(fc['batch_size'], fc['paths'] - begin)
        sim = model.simulate(n, fc['horizon_months'], model_rng(fc['seed'], model_name, 701, batch), start=ctx.lc.cfg.simulation.start_state)
        res = simulate_overlay(sim.asset_log + delta, hist, seed, initial_off, matrix, weights, benchmark,
                               model_rng(fc['seed'], model_name, 702, batch), fc, extra)
        parts.append({f"{c['name']}_month{m}": res['wealth'][k][:, m] for k, c in enumerate(fc['cases']) for m in cfg['checkpoint_months']})
        print('PROGRESS', begin + n, '/', fc['paths'], flush=True)
    df = pd.DataFrame({k: np.concatenate([p[k] for p in parts]) for k in parts[0]});df.index.name = 'path'
    out = root / cfg['output_file'];out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, float_format='%.2f');print('WROTE', out)
    # The archived per-path CSV is stored to the cent, so compare after rounding.
    ref = pd.read_csv(root / cfg['verify_against'], index_col='path')
    last = max(cfg['checkpoint_months'])
    if last == fc['horizon_months']:
        for c in fc['cases']:
            diff = np.abs(df[f"{c['name']}_month{last}"].round(2).to_numpy() - ref[c['name']].to_numpy()).max()
            if diff > 0.011:raise RuntimeError('Paths differ from archived run for ' + c['name'] + ': ' + str(diff))
        print('VERIFIED: final-month wealth identical (to the cent) to archived run for all cases')


if __name__ == '__main__':main()
