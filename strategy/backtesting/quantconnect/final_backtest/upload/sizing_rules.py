"""Explicit cash targets; no invented asset, cash yield, margin or borrowing."""
import math
from execution import target_quantities


def validate_config(c):
    keys = {'study_label', 'default_book', 'policies', 'gold_parking', 'capture'}
    if not isinstance(c, dict) or set(c) != keys:
        raise ValueError('SIZING CONFIG missing/unknown keys; expected ' + str(sorted(keys)))
    if not isinstance(c['study_label'], str) or not c['study_label']:
        raise ValueError('Missing study_label')
    if not isinstance(c['policies'], list) or not c['policies']:
        raise ValueError('Missing policies')
    names = []
    for p in c['policies']:
        if not isinstance(p, dict) or set(p) != {'name', 'kind', 'retention', 'parking'}:
            raise ValueError('Policy missing/unknown keys')
        if not isinstance(p['name'], str) or not p['name']:
            raise ValueError('Invalid policy name')
        if p['kind'] not in {'control', 'raw', 'fixed'} or p['parking'] not in {'cash', 'BIL', 'BIL_GLD', 'GLD'}:
            raise ValueError('Invalid policy kind/parking')
        x = p['retention']
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x <= 1:
            raise ValueError('retention must be finite and between zero and one')
        names.append(p['name'])
    if len(names) != len(set(names)) or c['default_book'] not in names:
        raise ValueError('Duplicate policy names or missing default_book')
    control = [p for p in c['policies'] if p['kind'] == 'control']
    if control != [{'name': 'annual_control', 'kind': 'control', 'retention': 1.0, 'parking': 'BIL'}]:
        raise ValueError('Exactly one unchanged annual native control is required')
    default = next(p for p in c['policies'] if p['name'] == c['default_book'])
    if default['kind'] != 'raw':
        raise ValueError('default_book must use raw geometry')
    gold = c['gold_parking']
    if not isinstance(gold, dict) or set(gold) != {'ticker', 'gold_share'}:
        raise ValueError('gold_parking missing/unknown keys; expected [\'gold_share\', \'ticker\']')
    if not isinstance(gold['ticker'], str) or not gold['ticker'] or gold['ticker'] == 'BIL':
        raise ValueError('Invalid gold_parking.ticker')
    x = gold['gold_share']
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 < x < 1:
        raise ValueError('gold_parking.gold_share must be strictly between zero and one')
    cap = c['capture']
    if not isinstance(cap, dict) or set(cap) != {'source_model', 'period_seconds', 'max_tag_characters', 'reason_chunk_characters'}:
        raise ValueError('Capture missing/unknown keys')
    if not isinstance(cap['source_model'], str) or not cap['source_model']:
        raise ValueError('Missing capture.source_model')
    for k in ['period_seconds', 'max_tag_characters', 'reason_chunk_characters']:
        if type(cap[k]) is not int or cap[k] <= 0:
            raise ValueError('Invalid capture.' + k)
    if cap['reason_chunk_characters'] + 500 > cap['max_tag_characters']:
        raise ValueError('reason chunks exceed packet budget')
    return c


class TargetWeights(dict):
    def __init__(self, positions, cash_fraction):
        super().__init__(positions)
        self.cash_fraction = cash_fraction
        self.validate()

    def validate(self):
        if (not math.isfinite(self.cash_fraction) or not 0 <= self.cash_fraction <= 1
                or any(not math.isfinite(w) or w < 0 for w in self.values())
                or abs(sum(self.values()) + self.cash_fraction - 1) > 1e-8):
            raise ValueError('Position weights plus explicit cash must sum to one')


def portfolio_targets(base, scale, parking_symbol, parking_policy, gold_symbol, gold_share):
    if not 0 <= scale <= 1 or abs(sum(base.values()) - 1) > 1e-8:
        raise ValueError('Invalid base basket or equity retention')
    positions = {s: w * scale for s, w in base.items() if w * scale > 0}
    if parking_policy == 'BIL':
        positions[parking_symbol] = (positions[parking_symbol] if parking_symbol in positions else 0) + 1 - scale
        return TargetWeights({s: w for s, w in positions.items() if w > 0}, 0.0)
    if parking_policy == 'BIL_GLD':
        if gold_symbol in positions or not 0 < gold_share < 1:
            raise ValueError('Gold parking overlaps the basket or has an invalid share')
        positions[parking_symbol] = (positions[parking_symbol] if parking_symbol in positions else 0) + (1 - scale) * (1 - gold_share)
        positions[gold_symbol] = (1 - scale) * gold_share
        return TargetWeights({s: w for s, w in positions.items() if w > 0}, 0.0)
    if parking_policy == 'GLD':
        if gold_symbol in positions:
            raise ValueError('Gold parking overlaps the basket')
        positions[gold_symbol] = 1 - scale
        return TargetWeights({s: w for s, w in positions.items() if w > 0}, 0.0)
    if parking_policy == 'cash':
        return TargetWeights(positions, 1 - scale)
    raise ValueError('Unknown defensive parking policy')


def quantities(nav, weights, prices, cash_buffer, quantity_step):
    if not isinstance(weights, TargetWeights):
        raise ValueError('Sizing book requires explicit TargetWeights including cash')
    weights.validate()
    investable = 1 - weights.cash_fraction
    if investable == 0:
        return {}
    normalized = {s: w / investable for s, w in weights.items()}
    return target_quantities(nav * investable, normalized, prices, cash_buffer, quantity_step)

RELEASE_ID = '2026-12-03-raw-sizing3-gold'
