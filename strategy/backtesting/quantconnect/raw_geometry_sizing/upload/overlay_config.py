"""Frozen second-study protocol. Deliberately not tuned to the viewed backtest."""
CONFIG = {
    'study_label': 'retrospective research protocol designed December 2026',
    'window': 60, 'reference_windows': 252,
    'lower_enter_quantile': 0.15, 'lower_exit_quantile': 0.35,
    'upper_enter_quantile': 0.85, 'upper_exit_quantile': 0.65,
    'eigenvalue_floor': 1e-8,
    'absorption_component_fraction': 0.2,
    'riemannian_lag': 60,
    'adcc_marginal_model': 'causal_ewma', 'adcc_ewma_decay': 0.94,
    'adcc_initial': [0.02, 0.90, 0.02],
    'adcc_stationarity_margin': 0.0001,
    'adcc_max_iterations': 200, 'adcc_ftol': 1e-8, 'adcc_logit_bound': 20,
    'kelly_window': 252, 'kelly_excess_mean_retained': 0.5,
    'kelly_variance_floor': 1e-8,
    'kelly_multipliers': {'kelly_full': 1.0, 'kelly_half': 0.5},
    'main_geometry': 'geometry_raw',
    'geometry_estimators': ['geometry_raw', 'geometry_lw', 'absorption', 'adcc_geometry', 'riemannian'],
    'method_first_publication_year': {'geometry_raw': 2026, 'geometry_lw': 2026,
        'absorption': 2010, 'adcc_geometry': 2003, 'riemannian': 2006,
        'kelly_full': 1956, 'kelly_half': 1956},
    'implementation_protocol_year': 2026,
}

RELEASE_ID = '2026-12-03-raw-sizing3-gold'
