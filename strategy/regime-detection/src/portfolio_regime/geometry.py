"""Daily raw-geometry overlay for paired monthly-model forecasts."""
import numpy as np


def contribution_schedule(contributions, months):
    schedule=np.zeros(months)
    seen=set()
    for row in contributions:
        if not isinstance(row,dict) or set(row)!={'month','amount'}:
            raise ValueError('Contribution requires exactly month and amount')
        month,amount=row['month'],row['amount']
        if type(month) is not int or not 1<=month<=months or month in seen:
            raise ValueError('Contribution month must be unique and inside the simulated horizon')
        if isinstance(amount,bool) or not isinstance(amount,(int,float)) or not np.isfinite(amount) or amount<0:
            raise ValueError('Contribution amount must be finite and nonnegative')
        seen.add(month);schedule[month-1]=amount
    return schedule


def log_volume(cov, floor):
    diagonal = np.diagonal(cov, axis1=-2, axis2=-1)
    if not np.isfinite(cov).all() or np.any(diagonal <= 0):
        raise ValueError('Invalid sector covariance in simulated geometry')
    sd = np.sqrt(diagonal)
    corr = cov / sd[..., :, None] / sd[..., None, :]
    eigen = np.linalg.eigvalsh(corr)
    return .5 * np.log(np.maximum(eigen, floor)).mean(axis=-1)


class RollingGeometry:
    def __init__(self, history, paths, cfg):
        self.cfg = cfg
        w, n = cfg['window'], cfg['reference_windows']
        if history.ndim != 2 or len(history) < w+n or history.shape[1] >= w:
            raise ValueError('Insufficient daily sector history')
        history = history[-(w+n):]
        if not np.isfinite(history).all():raise ValueError('Nonfinite sector history')
        scores = [log_volume(np.cov(history[i:i+w], rowvar=False), cfg['eigenvalue_floor']) for i in range(n+1)]
        self.window = np.broadcast_to(history[-w:], (paths,w,history.shape[1])).copy()
        self.scores = np.broadcast_to(scores, (paths,n+1)).copy()
        self.total = self.window.sum(axis=1)
        self.cross = np.einsum('pti,ptj->pij',self.window,self.window)
        self.pointer = 0

    def review(self, previous):
        entry = np.quantile(self.scores[:,:-1],self.cfg['enter_quantile'],axis=1)
        exit = np.quantile(self.scores[:,:-1],self.cfg['exit_quantile'],axis=1)
        score = self.scores[:,-1]
        return np.where(previous, score < exit, score <= entry)

    def advance(self, returns):
        if returns.shape != self.total.shape or not np.isfinite(returns).all():
            raise ValueError('Invalid simulated daily sector returns')
        old = self.window[:,self.pointer].copy()
        self.total += returns-old
        self.cross += np.einsum('pi,pj->pij',returns,returns)-np.einsum('pi,pj->pij',old,old)
        self.window[:,self.pointer] = returns
        w=self.cfg['window'];self.pointer=(self.pointer+1)%w
        cov=(self.cross-np.einsum('pi,pj->pij',self.total,self.total)/w)/(w-1)
        score=log_volume(cov,self.cfg['eigenvalue_floor'])
        self.scores[:,:-1]=self.scores[:,1:]
        self.scores[:,-1]=score


def daily_bridge(monthly_log, history_log, starts, days):
    """Resample joint daily blocks, remove their sums, impose model month totals."""
    rows=starts[:,None]+np.arange(days)[None,:]
    residual=history_log[rows].copy()
    residual-=residual.mean(axis=1,keepdims=True)
    result=residual+monthly_log[:,None,:]/days
    if not np.isfinite(result).all():raise ValueError('Nonfinite daily bridge')
    return result


def rebalance(holdings, weights, cost, tolerance, iterations):
    """Costs on traded securities only; the last column is untraded USD cash."""
    if holdings.shape!=weights.shape or np.any(weights<0) or not np.allclose(weights.sum(axis=1),1,atol=1e-12):
        raise ValueError('Invalid pathwise allocation')
    value=holdings.sum(axis=1);net=value.copy()
    for _ in range(iterations):
        traded=np.abs(net[:,None]*weights[:,:-1]-holdings[:,:-1]).sum(axis=1)
        new=value-cost*traded
        if np.max(np.abs(new-net)) <= tolerance*max(1.,value.max()):
            net=new;break
        net=new
    else:raise RuntimeError('Forecast transaction-cost solver did not converge')
    if np.any(net<=0):raise ValueError('Nonpositive simulated wealth')
    traded=np.abs(net[:,None]*weights[:,:-1]-holdings[:,:-1]).sum(axis=1)
    return net[:,None]*weights,value-net,traded


def parking_vectors(cases, extra_names):
    """Explicit parking mix per case over [BIL yield proxy] + extra simulated assets."""
    names=['BIL']+list(extra_names);out=[]
    for case in cases:
        rows=case['parking'];assets=[r['asset'] for r in rows]
        if len(assets)!=len(set(assets)) or not set(assets)<=set(names):
            raise ValueError('Unknown or duplicate parking asset in case '+case['name'])
        if abs(sum(r['weight'] for r in rows)-1)>1e-12 or any(r['weight']<0 for r in rows):
            raise ValueError('Parking weights must be nonnegative and sum to one: '+case['name'])
        out.append(np.array([sum(r['weight'] for r in rows if r['asset']==n) for n in names]))
    return out


def risk_off_baskets(cases, basket_weights, asset_sectors):
    """Risk-off stock weights per case: drop the listed sectors, then scale the rest so
    stocks total `retention` (kept at normal weight if they already total less)."""
    if len(asset_sectors)!=len(basket_weights):raise ValueError('Sector labels must match basket assets')
    out=[]
    for case in cases:
        drop=set(case['drop_sectors'])
        if drop and case['kind']!='geometry':raise ValueError('drop_sectors applies to geometry cases only: '+case['name'])
        if not drop<=set(s for s in asset_sectors if s is not None):raise ValueError('Unknown drop sector in '+case['name'])
        kept=np.array([0. if s in drop else w for s,w in zip(asset_sectors,basket_weights)])
        total=kept.sum()
        out.append(kept*(min(1.,case['retention']/total) if total>0 else 0.))
    return out


def simulate_overlay(monthly_log, history_log, seed_sector, initial_off, sector_matrix,
                     basket_weights, benchmark_index, rng, cfg, extra):
    """Every signal uses simulated observations available before its review day."""
    P,M,N=monthly_log.shape;days=cfg['days_per_month'];K=len(cfg['cases'])
    if len(basket_weights)!=N or sector_matrix.shape[0]!=N:raise ValueError('Asset order mismatch')
    X=len(extra['names'])
    if extra['resid'].shape!=(len(history_log),X) or extra['beta'].shape!=(X,) or extra['alpha'].shape!=(X,):
        raise ValueError('Extra parking inputs must align with the daily bridge history')
    park=parking_vectors(cfg['cases'],extra['names'])
    off_basket=risk_off_baskets(cfg['cases'],basket_weights,extra['asset_sectors'])
    geometry=RollingGeometry(seed_sector,P,cfg['geometry'])
    off=np.full(P,initial_off,dtype=bool)
    holdings=np.zeros((K,P,N+2+X));holdings[:,:,-1]=cfg['initial_wealth']
    wealth=np.empty((K,P,M+1));wealth[:,:,0]=cfg['initial_wealth']
    twr_index=np.ones((K,P));peak=np.ones((K,P));dd=np.zeros((K,P))
    monthly_index=np.ones((K,P,M+1))
    previous_value=np.full((K,P),cfg['initial_wealth'])
    flows=contribution_schedule(cfg['contributions'],M)
    costs=np.zeros((K,P));turnover=np.zeros((K,P));exposures=np.zeros((K,P));off_days=np.zeros(P)
    cost=(cfg['fee_bps']+cfg['slippage_bps'])/10000
    parking_g=(1+cfg['parking_annual_return'])**(1/(12*days))
    cash_g=(1+cfg['cash_annual_return'])**(1/(12*days))
    executed=np.zeros((K,P),dtype=int)

    def targets(case,state):
        weights=np.zeros((P,N+2+X));k=[c['name'] for c in cfg['cases']].index(case['name'])
        if case['kind']=='benchmark':
            weights[:,benchmark_index]=1
        else:
            if case['kind']=='geometry':
                stocks=np.where(state[:,None],off_basket[k][None,:],basket_weights[None,:])
            else:stocks=np.broadcast_to(case['retention']*basket_weights,(P,N))
            budget=1-cfg['cash_buffer']
            weights[:,:N]=budget*stocks
            weights[:,N:N+1+X]=budget*(1-stocks.sum(axis=1))[:,None]*park[k][None,:]
            weights[:,-1]=cfg['cash_buffer']
        return weights

    for k,case in enumerate(cfg['cases']):
        holdings[k],fee,traded=rebalance(holdings[k],targets(case,off),cost,cfg['cost_solver_tolerance'],cfg['cost_solver_iterations'])
        costs[k]+=fee;turnover[k]+=traded
    pending=None
    for month in range(M):
        starts=rng.integers(0,len(history_log)-days+1,size=P)
        daily=daily_bridge(monthly_log[:,month],history_log,starts,days)
        if not np.allclose(daily.sum(axis=1),monthly_log[:,month],rtol=1e-10,atol=1e-12):
            raise RuntimeError('Daily bridge changed a monthly model return')
        for day in range(days):
            simple=np.expm1(daily[:,day]);gross=simple+1
            if not np.isfinite(gross).all() or np.any(gross<=0):raise ValueError('Invalid simulated asset return; no clipping')
            holdings[:,:,:N]*=gross[None,:,:]
            holdings[:,:,N]*=parking_g;holdings[:,:,-1]*=cash_g
            if X:
                x_log=extra['alpha'][None,:]+extra['beta'][None,:]*daily[:,day,benchmark_index][:,None]+extra['resid'][starts+day]
                holdings[:,:,N+1:N+1+X]*=np.exp(x_log)[None,:,:]
            if day==0 and pending is not None:
                state,annual,changed=pending
                for k,case in enumerate(cfg['cases']):
                    due=np.ones(P,dtype=bool) if annual and case['kind']!='benchmark' else changed if case['kind']=='geometry' else np.zeros(P,dtype=bool)
                    if due.any():
                        target=targets(case,state)
                        h,fee,traded=rebalance(holdings[k,due],target[due],cost,cfg['cost_solver_tolerance'],cfg['cost_solver_iterations'])
                        holdings[k,due]=h;costs[k,due]+=fee;turnover[k,due]+=traded;executed[k,due]+=1
                off=state;pending=None
            value=holdings.sum(axis=2)
            flow=flows[month] if day==days-1 else 0.
            if flow:
                # End-of-month funding follows the existing MC convention.
                # Invest only the new capital at current active targets, without
                # selling existing positions or anticipating tomorrow's signal fill.
                cash=np.zeros((P,N+2+X));cash[:,-1]=flow
                for k,case in enumerate(cfg['cases']):
                    investment,fee,traded=rebalance(cash,targets(case,off),cost,
                        cfg['cost_solver_tolerance'],cfg['cost_solver_iterations'])
                    holdings[k]+=investment;costs[k]+=fee;turnover[k]+=traded
                value=holdings.sum(axis=2)
            if not np.isfinite(value).all() or np.any(value<=0):raise ValueError('Nonfinite/nonpositive forecast NAV')
            net_return=(value-flow)/previous_value
            if np.any(net_return<=0):raise ValueError('Nonpositive flow-adjusted gross return')
            twr_index*=net_return
            peak=np.maximum(peak,twr_index);dd=np.maximum(dd,1-twr_index/peak)
            previous_value=value
            exposures+=holdings[:,:,:N].sum(axis=2)/value
            off_days+=off
            # Exclude this review day's simulated return, as in production.
            if day==days-1 and month<M-1:
                new=geometry.review(off)
                pending=(new,(month+1)%12==0,new!=off)
            geometry.advance(simple@sector_matrix)
        wealth[:,:,month+1]=holdings.sum(axis=2)
        monthly_index[:,:,month+1]=twr_index
    if cfg['terminal_liquidation_cost']:
        fees=cost*holdings[:,:,:-1].sum(axis=2)
        before=wealth[:,:,-1].copy()
        wealth[:,:,-1]-=fees;costs+=fees
        twr_index*=wealth[:,:,-1]/before
        monthly_index[:,:,-1]=twr_index
        dd=np.maximum(dd,1-twr_index/peak)
    return {'wealth':wealth,'monthly_twr':monthly_index[:,:,1:]/monthly_index[:,:,:-1]-1,
        'drawdown':dd,'costs':costs,'turnover_dollars':turnover,
        'mean_equity_weight':exposures/(M*days),'risk_off_fraction':off_days/(M*days),'executions':executed}
