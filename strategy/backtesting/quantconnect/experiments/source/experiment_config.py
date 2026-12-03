"""Frozen research settings, not parameters optimized against the viewed baseline."""
EXPERIMENT = {
    'name':'annual_control', 'quarterly_rebalance':False, 'risk_method':'none',
    'quarter_months':[1,4,7,10], 'review_frequency':'month_end',
    'parking_ticker':'BIL', 'minimum_scale_change':0.05,
    'signal_lag':'exclude_decision_session', 'history_extra_calendar_days':40,
    'history_calendar_multiplier':1.6, 'volatility_window':63,
    'signal_history_recovery':'daily_then_hourly_exact_close',
    'signal_recovery_max_sessions_per_symbol':5,
    'missing_signal_policy':'retain_previous_scale_and_flag',
    'target_volatility':0.12, 'minimum_risk_scale':0.20,
    'regime_risk_scale':0.35, 'hmm_observations':504,
    'hmm_max_iterations':150, 'hmm_tolerance':0.00001,
    'hmm_variance_floor':0.000001, 'hmm_density_floor':1e-300,
    'hmm_initial_stay':0.97, 'hmm_transition_stay_prior':20.0,
    'hmm_transition_switch_prior':1.0, 'hmm_enter_probability':0.70,
    'hmm_exit_probability':0.30,
    'geometry_tickers':['XLB','XLE','XLF','XLI','XLK','XLP','XLU','XLV','XLY'],
    'geometry_window':60, 'geometry_reference_windows':252,
    'geometry_enter_quantile':0.15, 'geometry_exit_quantile':0.35,
    'geometry_eigenvalue_floor':1e-8, 'geometry_normalization':'per_dimension',
    'portfolio_hmm_return_source':'unscaled_current_target_weights',
    'portfolio_geometry_source':'target_weight_sector_sleeves',
    'window_policy':'report_actual_without_claiming_requested_completion',
}
RELEASE_ID = '2026-12-01-management1'

# Full 2 x 6 factorial: the same annual selections, two rebalance schedules,
# and six sizing policies. No full-period tuning is performed.
ABLATION = {
    'books': [
        {'name':'annual_control','quarterly_rebalance':False,'risk_method':'none'},
        {'name':'quarterly','quarterly_rebalance':True,'risk_method':'none'},
        {'name':'volatility','quarterly_rebalance':False,'risk_method':'volatility'},
        {'name':'quarterly_volatility','quarterly_rebalance':True,'risk_method':'volatility'},
        {'name':'hmm','quarterly_rebalance':False,'risk_method':'hmm'},
        {'name':'quarterly_hmm','quarterly_rebalance':True,'risk_method':'hmm'},
        {'name':'geometry','quarterly_rebalance':False,'risk_method':'geometry'},
        {'name':'quarterly_geometry','quarterly_rebalance':True,'risk_method':'geometry'},
        {'name':'portfolio_hmm','quarterly_rebalance':False,'risk_method':'portfolio_hmm'},
        {'name':'quarterly_portfolio_hmm','quarterly_rebalance':True,'risk_method':'portfolio_hmm'},
        {'name':'portfolio_geometry','quarterly_rebalance':False,'risk_method':'portfolio_geometry'},
        {'name':'quarterly_portfolio_geometry','quarterly_rebalance':True,'risk_method':'portfolio_geometry'},
    ],
    'native_control':'annual_control','nav_tolerance_usd':0.05,
    'cash_tolerance_usd':0.05,'quantity_tolerance':0.000002,
    'native_delisting_tag':'Liquidate from delisting',
    'save_object_store':False,'artifact_prefix':'management_ablation',
    'maximum_virtual_fills':100000,
    'plot_books':['annual_control','quarterly','volatility','quarterly_volatility',
        'portfolio_hmm','quarterly_portfolio_hmm','portfolio_geometry','quarterly_portfolio_geometry'],
    'plot_risk_scales':False,'maximum_custom_series':10,
}

# Free-account-compatible, readable allocation metadata; no raw vendor data.
ALLOCATION_CAPTURE = {
    'transport':'downloadable_insights', 'source_model':'allocation_archive_v1',
    'period_seconds':60, 'max_tag_characters':2000, 'max_holdings':500,
}
