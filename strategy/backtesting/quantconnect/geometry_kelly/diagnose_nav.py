"""Describe exported NAV paths; this does not reconstruct detector states or forecasts."""
import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


def drawdown(values):
    peak = values[0]
    worst = 0.0
    for value in values:
        peak = max(peak, value)
        worst = min(worst, value / peak - 1)
    return worst


def diagnose(data, cfg):
    chart = data['charts']['Ablation NAV']['series']
    paths = {}
    dates = None
    for name in cfg['series']:
        points = chart[name]['values']
        stamps = [int(p[0]) for p in points]
        values = [float(p[1]) for p in points]
        if not stamps or stamps != sorted(set(stamps)):
            raise ValueError('Empty, duplicated or unordered NAV dates: ' + name)
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError('Invalid NAV: ' + name)
        if dates is not None and stamps != dates:
            raise ValueError('NAV paths do not share exact dates: ' + name)
        dates = stamps
        paths[name] = values
    expected = int(data['runtimeStatistics']['Ablation observations'])
    if len(dates) != expected:
        raise ValueError('Chart is incomplete: observed versus reported session count')
    labels = [datetime.fromtimestamp(s, timezone.utc).date().isoformat() for s in dates]
    base = paths[cfg['baseline']]
    # Episodes start at a running high and end upon recovery of that same high.
    # These dates are retrospective evaluation labels, never trading inputs.
    episodes = []
    peak = trough = 0
    for i in range(1, len(base)):
        if base[i] >= base[peak]:
            if base[trough] / base[peak] - 1 <= -cfg['episode_drawdown_threshold']:
                episodes.append((peak, trough, i, True))
            peak = trough = i
        elif base[i] < base[trough]:
            trough = i
    if base[trough] / base[peak] - 1 <= -cfg['episode_drawdown_threshold']:
        episodes.append((peak, trough, len(base) - 1, False))
    events = []
    for start, low, end, recovered in episodes:
        events.append({
            'baseline_peak': labels[start], 'baseline_trough': labels[low],
            'episode_end': labels[end], 'baseline_recovered': recovered,
            'methods': {name: {
                'peak_to_baseline_trough_return': v[low] / v[start] - 1,
                'baseline_trough_to_episode_end_return': v[end] / v[low] - 1,
                'whole_episode_return': v[end] / v[start] - 1,
                'within_episode_max_drawdown': drawdown(v[start:end + 1]),
            } for name, v in paths.items()}})
    years = []
    for year in sorted(set(d[:4] for d in labels)):
        positions = [i for i, day in enumerate(labels) if day.startswith(year)]
        start = max(0, positions[0] - 1)
        end = positions[-1]
        years.append({'year': year, 'start': labels[start], 'end': labels[end],
                      'returns': {name: v[end] / v[start] - 1 for name, v in paths.items()}})
    runtime = data['runtimeStatistics']
    return {'source_name': data['state']['Name'], 'platform_status': data['state']['Status'],
            'research_status': runtime['Ablation status'], 'first_close': labels[0],
            'last_close': labels[-1], 'observations': len(labels), 'config': cfg,
            'limitations': [
                'Descriptive analysis of an already viewed historical sample, not out-of-sample validation.',
                'NAV paths cannot identify exact signal dates, thresholds, false alarms or missed-review reasons.',
                'Drawdown episodes use the baseline, not an independent definition of market stress.',
                'First and final calendar years are partial; calendar returns are not annualized.',
                'Within-episode drawdown starts its running peak at the episode start.',
            ], 'drawdown_episodes': events, 'calendar_returns': years}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    keys = {'results', 'output', 'baseline', 'series', 'episode_drawdown_threshold'}
    if not isinstance(cfg, dict):
        raise ValueError('Diagnostic config must be an object')
    if set(cfg) != keys:
        raise ValueError('Config missing=' + str(sorted(keys - set(cfg))) +
                         ' unknown=' + str(sorted(set(cfg) - keys)))
    if (not isinstance(cfg['series'], list) or len(cfg['series']) != len(set(cfg['series']))
            or cfg['baseline'] not in cfg['series']):
        raise ValueError('Specify unique series including baseline')
    threshold = cfg['episode_drawdown_threshold']
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 < threshold < 1:
        raise ValueError('episode_drawdown_threshold must be between zero and one')
    print('CONFIG SOURCE: ' + str(args.config.resolve()))
    print(json.dumps(cfg, sort_keys=True))
    source = Path(cfg['results'])
    result = diagnose(json.loads(source.read_text()), cfg)
    result['source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    target = Path(cfg['output'])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('SAVED: ' + str(target.resolve()))
    print(json.dumps(result['drawdown_episodes'], indent=2))


if __name__ == '__main__':
    main()
