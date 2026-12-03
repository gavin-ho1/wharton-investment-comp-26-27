"""Durable readable signal diagnostics through the already verified Insights transport."""
import json
from datetime import timedelta


class ReviewCapture:
    def __init__(self, algorithm, config, detector_config, insight_type, direction):
        self.a = algorithm
        self.config = config
        self.detector_config = detector_config
        self.insight_type = insight_type
        self.direction = direction
        self.seen = set()
        self.count = 0

    def emit(self, key, record):
        if key in self.seen:
            return
        c = self.config['capture']
        payload = {'diagnostic': c['source_model'], 'run_id': str(self.a.algorithm_id), **record}
        tag = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)
        if len(tag) > c['max_tag_characters']:
            raise RuntimeError('Review diagnostic exceeds configured readable packet size')
        insight = self.insight_type.price(self.a.market, timedelta(seconds=c['period_seconds']),
            self.direction, source_model=c['source_model'], weight=0., tag=tag)
        self.a.emit_insights(insight)
        accepted = {str(i.id): i for i in self.a.insights.get_insights()}
        if str(insight.id) not in accepted or accepted[str(insight.id)].tag != tag:
            raise RuntimeError('Review diagnostic packet was not persisted by Insights')
        self.seen.add(key)
        self.count += 1
        self.a.set_runtime_statistic('Raw signal archive', str(self.count) + ' packets; Download Insights')

    def save(self, managers):
        # All raw sizing/parking variants use the same basket, dates and detector.
        manager = managers[self.config['default_book']]
        self.emit(('study',), {'kind': 'study', 'label': self.config['study_label'],
            'default_book': self.config['default_book'], 'detector': self.detector_config,
            'execution': self.a.cfg['execution'], 'cash_interest': 'zero; no BIL return credited to cash'})
        for p in self.config['policies']:
            self.emit(('policy', p['name']), {'kind': 'policy', 'policy': p})
        for row in manager.decisions:
            day = row['decision_date']
            self.emit(('review', day), {'kind': 'review', **row})
        for row in manager.missed_reviews:
            detail = {k: v for k, v in row.items() if k not in {'reason', 'kind'}}
            reason = row['reason']
            n = self.config['capture']['reason_chunk_characters']
            chunks = [reason[i:i+n] for i in range(0, len(reason), n)]
            for i, chunk in enumerate(chunks):
                self.emit(('missed', row['date'], i), {'kind': 'missed_review', **detail,
                    'review_kind': row['kind'],
                    'reason_part': chunk, 'part_index': i, 'part_count': len(chunks)})

RELEASE_ID = '2026-12-03-raw-sizing3-gold'
