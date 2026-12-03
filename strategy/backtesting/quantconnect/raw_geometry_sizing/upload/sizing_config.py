"""Third study: raw geometry, position sizing and defensive parking only."""
CONFIG = {
    'study_label': 'retrospective raw geometry sizing study designed December 2026',
    'default_book': 'raw_bil_35',
    'policies': [
        {'name': 'annual_control', 'kind': 'control', 'retention': 1.0, 'parking': 'BIL'},
        {'name': 'raw_bil_00', 'kind': 'raw', 'retention': 0.0, 'parking': 'BIL'},
        {'name': 'raw_bil_15', 'kind': 'raw', 'retention': 0.15, 'parking': 'BIL'},
        {'name': 'raw_bil_35', 'kind': 'raw', 'retention': 0.35, 'parking': 'BIL'},
        {'name': 'raw_bil_50', 'kind': 'raw', 'retention': 0.50, 'parking': 'BIL'},
        {'name': 'raw_bil_65', 'kind': 'raw', 'retention': 0.65, 'parking': 'BIL'},
        {'name': 'raw_bil_85', 'kind': 'raw', 'retention': 0.85, 'parking': 'BIL'},
        {'name': 'raw_cash_00', 'kind': 'raw', 'retention': 0.0, 'parking': 'cash'},
        {'name': 'raw_cash_15', 'kind': 'raw', 'retention': 0.15, 'parking': 'cash'},
        {'name': 'raw_cash_35', 'kind': 'raw', 'retention': 0.35, 'parking': 'cash'},
        {'name': 'raw_cash_50', 'kind': 'raw', 'retention': 0.50, 'parking': 'cash'},
        {'name': 'raw_cash_65', 'kind': 'raw', 'retention': 0.65, 'parking': 'cash'},
        {'name': 'raw_cash_85', 'kind': 'raw', 'retention': 0.85, 'parking': 'cash'},
        {'name': 'fixed_bil_35', 'kind': 'fixed', 'retention': 0.35, 'parking': 'BIL'},
        {'name': 'fixed_bil_65', 'kind': 'fixed', 'retention': 0.65, 'parking': 'BIL'},
        {'name': 'fixed_bil_84', 'kind': 'fixed', 'retention': 0.84, 'parking': 'BIL'},
        # Side checks added after viewing BIL results: risk-off money split BIL/gold, or all gold.
        {'name': 'raw_bilgld_35', 'kind': 'raw', 'retention': 0.35, 'parking': 'BIL_GLD'},
        {'name': 'raw_gld_35', 'kind': 'raw', 'retention': 0.35, 'parking': 'GLD'},
    ],
    'gold_parking': {'ticker': 'GLD', 'gold_share': 0.5},
    'capture': {
        'source_model': 'raw_geometry_reviews_v1', 'period_seconds': 60,
        'max_tag_characters': 2000, 'reason_chunk_characters': 600,
    },
}

RELEASE_ID = '2026-12-03-raw-sizing3-gold'
