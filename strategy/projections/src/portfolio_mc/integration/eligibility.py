"""Explicit allowed-universe and meaningful-holding gates."""
from pathlib import Path
import numpy as np
import pandas as pd


def validate_allocation(tickers,weights,allowed,minimum_count,material_weight,max_deletions,max_weight,tolerance):
    tickers=list(tickers);w=np.asarray(weights,float);allowed=list(allowed)
    if len(set(tickers))!=len(tickers) or len(set(allowed))!=len(allowed):raise ValueError('duplicate universe/holding tickers')
    if set(tickers)-set(allowed):raise ValueError(f'new investments outside allowed universe: {sorted(set(tickers)-set(allowed))}')
    if not np.isfinite(w).all() or (w < -tolerance).any() or abs(w.sum()-1)>tolerance:
        raise ValueError('allocation must be finite, long-only and sum to one')
    if (w>max_weight+tolerance).any():raise ValueError('position cap violated')
    full=pd.Series(w,index=tickers).reindex(allowed,fill_value=0).values
    meaningful=full>=material_weight-tolerance
    count=int(meaningful.sum());deleted=[t for t,ok in zip(allowed,meaningful) if not ok]
    if count<minimum_count or len(deleted)>max_deletions:
        raise ValueError(f'{count} meaningful holdings; require >= {minimum_count} at weight >= {material_weight:.2%}; at most {max_deletions} deletions/immaterial positions (found {deleted})')
    return {'meaningful_holdings':count,'material_weight':material_weight,'deletions_or_immaterial':deleted,'max_weight':float(w.max())}
