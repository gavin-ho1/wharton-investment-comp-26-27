"""Annual stock selection for primary HRC + dated thematic-stock replay."""
from AlgorithmImports import *
from collections import Counter
from datetime import timedelta
from time import perf_counter
import json, math
import numpy as np
import pandas as pd
from fundamentals import value, number, snapshot, cheap_screen, collect_statements, features, MissingData
from factor_math import screen_failures, rank
from execution import required_work_steps
from portfolio import allocate
from hrc import load_archive, report_at, eligibility_names, normalize_name, select_clients
from thematic import historical_members, theme_snapshot, theme_features, select_themes, investable_prices, defense_features, select_defense

class HistoricalSelectionEngine:

    def __init__(self, algorithm):
        self.algorithm = algorithm

    def initialize_historical_selection(self):
        self.algorithm.hrc_archive = load_archive()
        self.algorithm.theme_universes = {}
        self.algorithm.theme_cache = {}
        self.algorithm.pending_role_ids = {}
        self.algorithm.log('HRC_SOURCE: embedded hrc_data.py; exact employer-name matching; publication/revision guards; archive provenance in backtesting/hrc/archive.json')
        for decision in self.algorithm.decisions:
            report = report_at(self.algorithm.hrc_archive, decision, self.algorithm.cfg['client']['max_report_age_days'])
            self.algorithm.log('HRC_REPORT_SCHEDULE ' + json.dumps({'formation': str(decision), 'report': report['year'], 'available_at': report['available_at'], 'pdf_sha256': report['pdf_sha256'], 'source_url': report['source_url']}))
        sources = list(self.algorithm.cfg['theme']['themes'].values()) + [self.algorithm.cfg['defense']]
        for spec in sources:
            for ticker in spec['etfs']:
                if ticker not in self.algorithm.theme_universes:
                    self.algorithm.theme_universes[ticker] = self.algorithm.add_universe(self.algorithm.universe.etf(ticker, Market.USA, self.algorithm.universe_settings, self._empty_theme_universe))
        self._theme_memberships(pd.Timestamp(self.algorithm.decisions[0]))
        self.algorithm.log('THEME_DATA_PREFLIGHT_COMPLETE: dated ETF membership loaded; funds are candidate sources, not holdings')

    def _check_role_candidates(self, candidates):
        if not any((c['factor_enabled'] for c in candidates)):
            raise RuntimeError('No preliminary factor candidates; inspect screen coverage before long replay')
        if sum((c['client_enabled'] for c in candidates)) < self.algorithm.cfg['client']['minimum_holdings']:
            raise RuntimeError('Insufficient HRC issuer-name/size matches before historical screening')
        if sum((c['defense_enabled'] for c in candidates)) < self.algorithm.cfg['defense']['minimum_holdings']:
            raise RuntimeError('Insufficient historical defense candidates before screening')
        for theme in self.algorithm.cfg['theme']['themes']:
            count = sum((c['theme_current'] is not None and theme in c['themes'] for c in candidates))
            if count < self.algorithm.cfg['theme']['minimum_per_theme']:
                raise RuntimeError('Insufficient historical ' + theme + ' candidates before screening')

    def _check_theme_company_capacity(self,candidates):
        pools={name:set() for name in self.algorithm.cfg['theme']['themes']}
        for candidate in candidates:
            if candidate['theme_current'] is not None:
                for name in pools:
                    if name in candidate['themes']:
                        pools[name].add(candidate['company'])
        minimum=self.algorithm.cfg['theme']['minimum_per_theme']
        slots=[name for name in pools for _ in range(minimum)]
        assigned={}
        def match(name,seen):
            for company in sorted(pools[name]):
                if company in seen:
                    continue
                seen.add(company)
                if company not in assigned or match(assigned[company],seen):
                    assigned[company]=name
                    return True
            return False
        if any(not match(name,set()) for name in slots):
            raise RuntimeError('Insufficient distinct thematic companies across overlapping themes before fundamental screening')
        self.algorithm.log('FORMATION_THEME_OVERLAP '+json.dumps({name:{'companies':len(pool),
            'shared_with_other_themes':len(pool & set().union(*(other for key,other in pools.items() if key!=name)))}
            for name,pool in pools.items()},sort_keys=True))

    def _empty_theme_universe(self, constituents):
        return []

    def _theme_memberships(self, cutoff):
        key = str(cutoff.date())
        if key in self.algorithm.theme_cache:
            return self.algorithm.theme_cache[key]
        t = self.algorithm.cfg['theme']
        start = cutoff - pd.Timedelta(days=t['membership_lookback_days'])
        end = cutoff - pd.Timedelta(days=t['publication_buffer_days'])
        by_sid = {}
        sources = list(t['themes'].items()) + [('defense', self.algorithm.cfg['defense'])]
        for theme, spec in sources:
            total = set()
            for ticker in spec['etfs']:
                series = self.algorithm.history(self.algorithm.theme_universes[ticker], start.to_pydatetime(), end.to_pydatetime(), Resolution.DAILY, flatten=False)
                try:
                    members, observed = historical_members(series, cutoff, t)
                except RuntimeError as exc:
                    raise RuntimeError('Historical thematic data unavailable for ' + ticker + ' at ' + key + ': ' + str(exc)) from exc
                total.update(members)
                for sid in members:
                    by_sid.setdefault(sid, set()).add(theme)
                self.algorithm.log('THEME_SOURCE ' + json.dumps({'formation': key, 'theme': theme, 'etf': ticker, 'observed_at': str(observed), 'members': len(members), 'publication_buffer_days': t['publication_buffer_days']}))
            if not total:
                raise RuntimeError('No historical thematic membership for ' + theme)
        self.algorithm.theme_cache[key] = by_sid
        return by_sid

    def _select(self, fundamentals):
        try:
            return self._select_at_date(fundamentals)
        except Exception as exc:
            self.algorithm.replay_failure = type(exc).__name__
            self.algorithm.debug('REPLAY_FAILURE phase=' + self.algorithm.replay_phase + ' exception=' + self.algorithm.replay_failure)
            raise

    def _select_at_date(self, fundamentals):
        if self.algorithm._cached_prefix.owns_next_slot():
            return self.algorithm._cached_prefix.select()
        if self.algorithm._universe_refresh is not None:
            selected = self.algorithm._universe_refresh
            self.algorithm._universe_refresh = None
            return selected
        if self.algorithm._formation_work is not None:
            if self.algorithm.time.date() != self.algorithm.formation_date:
                raise RuntimeError('Annual formation did not finish on its decision date')
            return Universe.UNCHANGED
        if self.algorithm.next_formation >= len(self.algorithm.decisions) or self.algorithm.time.date() < self.algorithm.decisions[self.algorithm.next_formation]:
            return Universe.UNCHANGED
        if self.algorithm.pending is not None:
            raise RuntimeError('Previous formation was not submitted')
        cutoff = pd.Timestamp(self.algorithm.time.date())
        self.algorithm.formation_date = self.algorithm.time.date()
        self.algorithm.replay_phase = 'freeze_decision_date_candidates'
        self.algorithm.debug('FORMATION_START date=' + str(cutoff.date()))
        a = self.algorithm.cfg['allocation']
        start = cutoff - pd.DateOffset(years=max(a['sector_lookback_years'], a['holding_lookback_years']))
        counts = Counter()
        exchange_counts = Counter()
        candidates = []
        symbols = {}
        theme_members = self._theme_memberships(cutoff)
        report = report_at(self.algorithm.hrc_archive, cutoff, self.algorithm.cfg['client']['max_report_age_days'])
        hrc_names = eligibility_names(report)
        self.algorithm.log('FORMATION_HRC_REPORT ' + json.dumps({'report': report['year'], 'available_at': report['available_at'], 'employers': len(hrc_names)}))
        for f in fundamentals:
            counts['universe'] += 1
            if not f.has_fundamental_data:
                counts['no_fundamentals'] += 1
                continue
            try:
                exchange = str(value(f, 'CompanyReference.PrimaryExchangeID', None))
                exchange_counts[exchange] += 1
                if str(f.symbol.value) in self.algorithm.cfg['pit_watch_symbols']:
                    counts['pit_watch_present'] += 1
                    if exchange not in self.algorithm.cfg['reference_exchange_codes']:
                        counts['pit_watch_reference_unusable'] += 1
                counts['reference_fields_not_used_for_membership'] += 1
                sid = str(f.symbol.id)
                # Broad IYW membership supplies hardware candidates only after
                # applying the vendor snapshot's explicit hardware industry group.
                if sid in theme_members:
                    roles=set(theme_members[sid])
                    for role,allowed in self.algorithm.cfg['theme']['industry_group_filters'].items():
                        if role not in roles:
                            continue
                        try:
                            group=int(number(f,'AssetClassification.MorningstarIndustryGroupCode',None))
                        except MissingData:
                            roles.remove(role)
                            counts['theme_industry_group_missing']+=1
                            continue
                        if group not in allowed:
                            roles.remove(role)
                            counts['theme_industry_group_excluded']+=1
                    theme_members[sid]=roles
                issuer_name = str(value(f, 'CompanyReference.StandardName', None))
                hrc_eligible = normalize_name(issuer_name) in hrc_names
                if hrc_eligible:
                    counts['hrc_employer_name_matches'] += 1
                factor_current = None
                client_current = None
                thematic_current = None
                try:
                    if cheap_screen(f, self.algorithm.cfg, cutoff):
                        factor_current = snapshot(f, self.algorithm.cfg, cutoff)
                        factor_current['market_cap'] = number(f, 'MarketCap', None)
                        counts['factor_cheap_passed'] += 1
                    else:
                        counts['factor_cheap_failed'] += 1
                except MissingData as exc:
                    counts['factor:' + str(exc)] += 1
                cap = number(f, 'MarketCap', None)
                if hrc_eligible and cap > self.algorithm.cfg['client']['market_cap_min_usd']:
                    client_current = {'market_cap': cap}
                    counts['client_investable_size'] += 1
                defense_enabled = sid in theme_members and 'defense' in theme_members[sid] and (cap > self.algorithm.cfg['defense']['market_cap_min_usd'])
                if sid in theme_members and theme_members[sid] - {'defense'}:
                    counts['theme_historical_member_rows'] += 1
                    try:
                        thematic_current = theme_snapshot(f, self.algorithm.cfg, cutoff)
                    except MissingData as exc:
                        counts['theme:' + str(exc)] += 1
                if factor_current is None and client_current is None and (thematic_current is None) and (not defense_enabled):
                    continue
                company_raw = value(f, 'CompanyReference.CompanyId', None)
                if company_raw is None or not str(company_raw).strip():
                    raise MissingData('company_or_sector_missing')
                company = str(company_raw)
                code = str(int(number(f, 'AssetClassification.MorningstarSectorCode', None)))
                if not company or code not in self.algorithm.cfg['sector_codes']:
                    raise MissingData('company_or_sector_missing')
                sid = str(f.symbol.id)
                candidates.append({'sid': sid, 'current': factor_current if factor_current is not None else client_current, 'factor_enabled': factor_current is not None, 'client_enabled': client_current is not None, 'client_cap': cap, 'defense_enabled': defense_enabled, 'theme_current': thematic_current, 'themes': sorted(theme_members[sid]) if sid in theme_members else [], 'issuer_name': issuer_name, 'company': company, 'sector': self.algorithm.cfg['sector_codes'][code], 'symbol': f.symbol})
                symbols[sid] = f.symbol
            except MissingData as exc:
                counts[str(exc)] += 1
        self.algorithm.debug('FORMATION_EXCHANGE_CODES ' + json.dumps(dict(exchange_counts), sort_keys=True))
        self.algorithm.debug('FORMATION_PRECHECK ' + json.dumps(dict(counts), sort_keys=True))
        if not candidates:
            self.algorithm.debug('FORMATION_COVERAGE ' + json.dumps(dict(counts), sort_keys=True))
            raise RuntimeError('No historical preliminary candidates; inspect coverage/mappings')
        self._check_role_candidates(candidates)
        work_minutes = self.algorithm._work_minutes_before_deadline()
        needed = required_work_steps(len(candidates), self.algorithm.cfg['runtime']['max_candidates_per_step'])
        if needed > work_minutes:
            raise RuntimeError('Insufficient same-day worker capacity: need ' + str(needed) + ' minute bars, have ' + str(work_minutes))
        self.algorithm._formation_work = {'cutoff': cutoff, 'start': start, 'candidates': candidates, 'symbols': symbols, 'cursor': 0, 'rows': [], 'client_rows': [], 'theme_rows': [], 'defense_rows': [], 'prices': {}, 'counts': counts, 'phase': 'prices'}
        self.algorithm._last_work_time = None
        self.algorithm.replay_phase = 'queued_historical_screen'
        self.algorithm.debug('FORMATION_QUEUED candidates=' + str(len(candidates)) + ' cutoff=' + str(cutoff.date()))
        return list(symbols.values())

    def _advance_formation(self):
        work = self.algorithm._formation_work
        if work is None or self.algorithm._last_work_time == self.algorithm.time:
            return
        if self.algorithm.time.date() != self.algorithm.formation_date:
            raise RuntimeError('Annual formation work spilled beyond its fixed decision date')
        deadline = self.algorithm._close_for_day() - timedelta(minutes=self.algorithm.cfg['execution']['formation_deadline_minutes_before_close'])
        if self.algorithm.time >= deadline:
            raise RuntimeError('Annual formation unfinished before same-day calculation deadline')
        self.algorithm._last_work_time = self.algorithm.time
        started = perf_counter()
        try:
            if work['phase'] == 'prices':
                self._prepare_formation_prices(work)
            elif work['phase'] == 'candidates':
                runtime = self.algorithm.cfg['runtime']
                remaining_minutes = max(1, int((deadline-self.algorithm.time).total_seconds()/60)-2)
                remaining = len(work['candidates'])-work['cursor']
                n = min(runtime['max_candidates_per_step'], max(runtime['candidates_per_step'], math.ceil(remaining/remaining_minutes)))
                for _ in range(n):
                    if work['cursor'] >= len(work['candidates']):
                        break
                    candidate = work['candidates'][work['cursor']]
                    self._process_candidate(work, candidate)
                    work['cursor'] += 1
                    if perf_counter()-started >= runtime['step_budget_seconds']:
                        break
                cursor = work['cursor']
                if cursor % self.algorithm.cfg['runtime']['progress_every_candidates'] == 0 or cursor == len(work['candidates']):
                    self.algorithm.debug('FORMATION_PROGRESS processed=' + str(cursor) + '/' + str(len(work['candidates'])) + ' passed=' + str(len(work['rows'])) + ' step_seconds=' + format(perf_counter() - started, '.2f') + ' cutoff=' + str(work['cutoff'].date()))
                if cursor == len(work['candidates']):
                    work['phase'] = 'allocation'
            elif work['phase'] == 'allocation':
                self._finish_formation(work)
            else:
                raise RuntimeError('Unknown annual formation work phase')
        except Exception as exc:
            self.algorithm.replay_failure = type(exc).__name__
            self.algorithm.debug('REPLAY_FAILURE phase=' + self.algorithm.replay_phase + ' exception=' + self.algorithm.replay_failure)
            raise

    def _prepare_formation_prices(self, work):
        self.algorithm.replay_phase = 'bulk_price_history'
        symbols = dict(work['symbols'])
        symbols.update(self.algorithm.proxy_symbols)
        work['prices'] = self.algorithm._price_histories(symbols, work['start'], work['cutoff'], DataNormalizationMode.SCALED_RAW)
        for reason,count in self.algorithm.price_history_rejections.items():
            work['counts']['price_history_rejected:'+reason]+=count
        if any((t not in work['prices'] for t in self.algorithm.cfg['proxies'])):
            raise RuntimeError('Missing historical proxy prices')
        market = work['prices'][self.algorithm.cfg['benchmark']]
        if len(market) < self.algorithm.cfg['allocation']['min_observations']:
            raise RuntimeError('Insufficient benchmark warmup')
        work['market'] = market
        # Every holding must cover the same recent estimation window. Separate
        # 95% coverage checks cannot guarantee a usable joint covariance sample.
        required_index = market.index[-(self.algorithm.cfg['allocation']['min_observations']+1):]
        if len(required_index) <= self.algorithm.cfg['allocation']['min_observations']:
            raise RuntimeError('Insufficient canonical joint history window')
        eligible = []
        for candidate in work['candidates']:
            sid = candidate['sid']
            if sid not in work['prices']:
                work['counts']['price_history_unavailable'] += 1
                continue
            if work['prices'][sid].reindex(required_index).isna().any():
                work['counts']['incomplete_shared_recent_price_window'] += 1
                continue


            candidate=dict(candidate)
            price=work['prices'][sid]
            if candidate['client_enabled']:
                try:
                    investable_prices(price,market,work['cutoff'],self.algorithm.cfg['client'])
                except MissingData as exc:
                    candidate['client_enabled']=False
                    work['counts']['price_precheck:client:'+str(exc)]+=1
            if candidate['defense_enabled']:
                try:
                    defense_features(price,market,work['cutoff'],self.algorithm.cfg)
                except MissingData as exc:
                    candidate['defense_enabled']=False
                    work['counts']['price_precheck:defense:'+str(exc)]+=1
            if candidate['theme_current'] is not None:
                try:
                    investable_prices(price,market,work['cutoff'],self.algorithm.cfg['theme'])
                    recent=price.reindex(market.index).tail(self.algorithm.cfg['theme']['momentum_lookback_days']+1)
                    if len(recent)!=self.algorithm.cfg['theme']['momentum_lookback_days']+1 or recent.isna().any():
                        raise MissingData('theme_insufficient_momentum')
                except MissingData as exc:
                    candidate['theme_current']=None
                    work['counts']['price_precheck:theme:'+str(exc)]+=1
            if candidate['factor_enabled'] or candidate['client_enabled'] or candidate['defense_enabled'] or candidate['theme_current'] is not None:
                eligible.append(candidate)
        work['candidates'] = eligible
        self.algorithm.debug('FORMATION_PRICE_PRECHECK '+json.dumps(dict(work['counts']),sort_keys=True))
        self._check_role_candidates(eligible)
        self._check_theme_company_capacity(eligible)
        if self.algorithm.previous_benchmark is None:
            self.algorithm.previous_benchmark = float(market.iloc[-1])
        work['rf'] = float(self.algorithm.risk_free_interest_rate_model.get_interest_rate((work['cutoff'] - pd.Timedelta(days=1)).to_pydatetime()))
        if not math.isfinite(work['rf']):
            raise RuntimeError('Historical risk-free model returned nonfinite rate')
        work['phase'] = 'candidates'
        self.algorithm.debug('FORMATION_PRICES_READY candidates=' + str(len(work['candidates'])) + ' cutoff=' + str(work['cutoff'].date()))

    def _process_candidate(self, work, candidate):
        self.algorithm.replay_phase = 'historical_stock_screen'
        cutoff, market, counts = (work['cutoff'], work['market'], work['counts'])
        sid, symbol = (candidate['sid'], candidate['symbol'])
        if sid not in work['prices']:
            counts['no_price_history'] += 1
            return
        price = work['prices'][sid]
        common = {'security_id': sid, 'company_id': candidate['company'], 'sector': candidate['sector']}
        if candidate['client_enabled']:
            try:
                investable_prices(price, market, cutoff, self.algorithm.cfg['client'])
                work['client_rows'].append({**common, 'market_cap': candidate['client_cap']})
                counts['client_eligible'] += 1
            except MissingData as exc:
                counts['client:' + str(exc)] += 1
        if candidate['defense_enabled']:
            try:
                v = defense_features(price, market, cutoff, self.algorithm.cfg)
                work['defense_rows'].append({**common, **v, 'market_cap': candidate['client_cap']})
                counts['defense_eligible'] += 1
            except MissingData as exc:
                counts['defense:' + str(exc)] += 1
        if candidate['theme_current'] is not None:
            try:
                investable_prices(price, market, cutoff, self.algorithm.cfg['theme'])
                start = cutoff - pd.DateOffset(years=self.algorithm.cfg['theme']['history_years'])
                hist = self.algorithm.history[Fundamental](symbol, start.to_pydatetime(), cutoff.to_pydatetime()) if np.isfinite(candidate['theme_current']['revenue']) else []
                v = theme_features(candidate['theme_current'], hist, price, market, cutoff, self.algorithm.cfg)
                work['theme_rows'].append({**common, **v, 'themes': candidate['themes']})
                counts['theme_eligible'] += 1
                if not np.isfinite(v['revenue_growth']):
                    counts['theme_growth_missing_neutral_rank'] += 1
            except MissingData as exc:
                counts['theme:' + str(exc)] += 1
        if not candidate['factor_enabled']:
            return
        try:
            a = self.algorithm.cfg['allocation']
            window = market.loc[market.index >= cutoff - pd.DateOffset(years=a['holding_lookback_years'])]
            if price.reindex(window.index).notna().mean() < a['min_history_fraction']:
                raise MissingData('insufficient_allocation_history')
            start = cutoff - pd.DateOffset(years=self.algorithm.cfg['fundamental_history_years'])
            hist = self.algorithm.history[Fundamental](symbol, start.to_pydatetime(), cutoff.to_pydatetime())
            annual, references = collect_statements(hist, self.algorithm.cfg, cutoff)
            v = features(candidate['current'], annual, references, price, market, work['rf'], cutoff, self.algorithm.cfg)
            eps_start = annual.tail(self.algorithm.cfg['screen']['annual_years'] + 1).period_end.iloc[0]
            splits = self.algorithm.history[Split](symbol, eps_start.to_pydatetime(), cutoff.to_pydatetime())
            if any((x.type == SplitType.SPLIT_OCCURRED and pd.Timestamp(x.end_time) < cutoff for x in splits)):
                v['eps_cagr'] = np.nan
                counts['EPS_omitted_split_window'] += 1
            if candidate['factor_enabled'] and (not self._record_screen_failures(v, counts)):
                work['rows'].append({**common, **v})
                counts['rankable_candidates'] += 1
        except MissingData as exc:
            counts[str(exc)] += 1
            if hasattr(exc, 'coverage'):
                for reason, count in exc.coverage.items():
                    counts['history:' + reason] += count

    def _record_screen_failures(self, features, counts):
        failures = screen_failures(features, self.algorithm.cfg['screen'])
        if not failures:
            return False
        counts['full_screen_failed'] += 1
        for reason in failures:
            name = reason.split(' must be strictly ')[0]
            kind = 'threshold' if np.isfinite(features[name]) else 'missing_or_nonfinite'
            counts['rule_failure:' + reason + ' [' + kind + ']'] += 1
        return True

    def _select_ranked_holdings(self, ranked):
        requested = self.algorithm.cfg['ranking']['top_n']
        selected = ranked.head(requested)
        if selected.empty:
            raise RuntimeError('No rankable historical companies after score coverage/share-class consolidation')
        policy = self.algorithm.cfg['ranking']['selection_policy']
        if policy == 'require_top_n' and len(selected) < requested:
            raise RuntimeError('Not enough distinct historical companies for strict top_n policy; see eligibility diagnostics')
        if policy not in {'up_to_top_n', 'require_top_n'}:
            raise RuntimeError('Unsupported holding-count policy')
        self.algorithm.debug('FORMATION_ELIGIBILITY ' + json.dumps({'policy': policy, 'maximum_stocks': requested, 'ranked_unique_companies': len(ranked), 'selected_stocks': len(selected), 'shortfall': max(requested - len(selected), 0)}, sort_keys=True))
        return selected

    def _finish_formation(self, work):
        self.algorithm.replay_phase = 'ranking_screened_companies'
        for reason, count in sorted(work['counts'].items()):
            if reason.startswith('rule_failure:'):
                self.algorithm.debug('FORMATION_RULE_FAILURE count=' + str(count) + ' ' + reason.removeprefix('rule_failure:'))
        compact = {reason: count for reason, count in work['counts'].items() if not reason.startswith('rule_failure:')}
        self.algorithm.debug('FORMATION_COVERAGE ' + json.dumps(compact, sort_keys=True))
        if not work['rows']:
            raise RuntimeError('No factor-screen survivors; cannot call this a complete strategy replay')
        ranked = rank(pd.DataFrame(work['rows']).set_index('security_id'), self.algorithm.cfg)
        factor_selected = self._select_ranked_holdings(ranked)
        client_selected = select_clients(work['client_rows'], self.algorithm.cfg)
        defense_selected = select_defense(work['defense_rows'], self.algorithm.cfg)
        theme_selected, theme_diag = select_themes(work['theme_rows'], self.algorithm.cfg)
        selected = pd.concat([factor_selected, client_selected, theme_selected, defense_selected])
        selected = selected.reset_index().drop_duplicates('company_id').set_index('security_id')
        company_to_sid = dict(zip(selected.company_id, selected.index))
        role_ids = {role: [company_to_sid[c] for c in frame.company_id] for role, frame in [('factor', factor_selected), ('client', client_selected), ('theme', theme_selected), ('defense', defense_selected)]}
        self.algorithm.pending_role_ids = role_ids
        self.algorithm.log('FORMATION_SELECTION_ROLES ' + json.dumps({'factor': len(factor_selected), 'hrc_client': len(client_selected), 'thematic': len(theme_selected), 'defense': len(defense_selected), 'hrc_requested': self.algorithm.cfg['client']['top_n'], 'hrc_shortfall': max(0, self.algorithm.cfg['client']['top_n'] - len(client_selected)), 'defense_estimated_betas': [float(x) for x in defense_selected.market_beta], 'unique_companies': len(selected), 'theme_details': theme_diag}, sort_keys=True))
        labels = selected.sector.copy()
        panels = {sid: work['prices'][sid] for sid in selected.index}
        symbols = dict(work['symbols'])
        for ticker, sector in self.algorithm.cfg['proxies'].items():
            panels[ticker] = work['prices'][ticker]
            labels.loc[ticker] = sector
            symbols[ticker] = self.algorithm.proxy_symbols[ticker]
        panel = pd.DataFrame(panels).reindex(work['market'].index)
        self.algorithm.replay_phase = 'EP_and_joint_allocation'
        self.algorithm.debug('FORMATION_ALLOCATION_START cutoff=' + str(work['cutoff'].date()))
        weights, diagnostics = allocate(panel, labels, set(self.algorithm.cfg['proxies']), work['market'], work['rf'], work['cutoff'], self.algorithm.cfg)
        if not np.isfinite(weights.to_numpy()).all() or (weights<0).any() or abs(float(weights.sum())-1)>1e-8:
            raise RuntimeError('Invalid allocation weights on formation date; nonnegative finite weights must sum to one')
        diagnostics['role_weights'] = {role: float(weights.reindex(ids).sum()) for role, ids in role_ids.items()}
        diagnostics['role_weights_overlap'] = True
        self.algorithm.debug('FORMATION_ALLOCATION ' + json.dumps(diagnostics, sort_keys=True))
        base_weights={symbols[name]:float(w) for name,w in weights.items()}
        self.algorithm._ablation.seed_price_history({symbols[name]:panel[name].dropna() for name in weights.index},work['cutoff'])
        self.algorithm.pending=self.algorithm._ablation.annual_targets(base_weights,work['cutoff'].date(),{symbols[name]:str(labels.loc[name]) for name in weights.index})
        self.algorithm.replay_phase = 'waiting_for_order_submission'
        self.algorithm.next_formation += 1
        self.algorithm._universe_refresh = [symbols[sid] for sid in selected.index]
        self.algorithm._formation_work = None


RELEASE_ID = '2026-12-01-management1'
