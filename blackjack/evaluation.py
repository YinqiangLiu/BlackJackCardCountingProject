"""Session-level calibration, censoring and grouped uncertainty."""
import numpy as np
from scipy.optimize import linprog
from scipy.stats import beta


def valid_mask(lengths, horizon, minimum=20):
    t = np.arange(horizon)[None,:]
    return (t >= minimum-1) & (t < lengths[:,None])


def session_max(scores, lengths, minimum=20):
    return np.max(np.where(valid_mask(lengths,scores.shape[1],minimum),scores,-np.inf),axis=1)


def calibrate(scores, lengths, labels, alpha=.01, minimum=20):
    """Split-conformal upper order statistic of NEGATIVE session maxima.

    Alert requires score > threshold, making ties conservative. Calibration
    sessions, rather than individual prefixes, are the exchangeable unit.
    Group dependence limits a literal finite-sample guarantee; test FPR and
    grouped intervals are always reported. Each negative policy alone supplies
    one independent calibration session per shoe-seed group.
    """
    maxima = session_max(scores,lengths,minimum)[labels==0]
    k = int(np.ceil((len(maxima)+1)*(1-alpha)))
    return float(np.inf if k > len(maxima) else np.sort(maxima)[k-1])


def alerts(scores, lengths, threshold, minimum=20):
    hit = (scores>threshold) & valid_mask(lengths,scores.shape[1],minimum)
    detected = hit.any(1)
    first = np.where(detected,np.argmax(hit,axis=1),lengths)
    return detected, first


def grouped_mean_ci(values, groups, seed=42, n_boot=1000):
    values = np.asarray(values,dtype=float)
    unique, inverse = np.unique(groups,return_inverse=True)
    sums = np.bincount(inverse,weights=values)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0,len(unique),(n_boot,len(unique)))
    means = sums[samples].sum(1)/counts[samples].sum(1)
    return float(np.mean(values)), float(np.quantile(means,.025)), float(np.quantile(means,.975))


def metrics(scores, data, threshold, minimum=20):
    detected, first = alerts(scores,data['lengths'],threshold,minimum)
    pos, neg = data['labels']==1, data['labels']==0
    result = {'threshold':threshold}
    for label, subset, value in [('detection',pos,detected),('false_alarm',neg,detected)]:
        if subset.any():
            m,lo,hi = grouped_mean_ci(value[subset],data['groups'][subset])
            result.update({label:m,label+'_lo':lo,label+'_hi':hi})
    if pos.any():
        # Undetected sessions are right-censored at their actual session end.
        restricted = np.where(detected,first+1,data['lengths'])
        result['mean_rounds_observed_until_alert_or_end'] = float(restricted[pos].mean())
        result['median_alert_round_detected_only'] = float(np.median(first[pos & detected]+1)) if (pos&detected).any() else None
    return result, detected, first


def policy_summary(data):
    profit = data['raw'][:,:,6].sum(1)
    before = data['raw'][:,:,4]
    wealth = before + data['raw'][:,:,6]
    valid = np.arange(before.shape[1])[None,:] < data['lengths'][:,None]
    wealth = np.where(valid,wealth,np.nan)
    initial = np.nanmax(np.where(np.arange(before.shape[1])[None,:]==0,before,np.nan),axis=1)
    running_peak = np.maximum.accumulate(np.nan_to_num(wealth,nan=-np.inf),axis=1)
    running_peak = np.maximum(running_peak,initial[:,None])
    drawdown = np.where(valid,(running_peak-wealth)/running_peak,0.).max(1)
    rows = []
    for pi,name in enumerate(data['policy_names']):
        subset = data['policy_ids']==pi
        mean,lo,hi = grouped_mean_ci(profit[subset],data['groups'][subset])
        successes=int(data['stop'][subset].sum()); n=int(subset.sum())
        # One session per independent seed for a fixed policy. Exact binomial
        # limits retain a nonzero upper bound when no stopping was observed.
        stoplo=0. if successes==0 else float(beta.ppf(.025,successes,n-successes+1))
        stophi=1. if successes==n else float(beta.ppf(.975,successes+1,n-successes))
        rows.append(dict(policy=str(name),n=int(subset.sum()),profit=mean,profit_lo=lo,profit_hi=hi,
                         stop_probability=float(data['stop'][subset].mean()),stop_lo=stoplo,stop_hi=stophi,
                         mean_drawdown=float(drawdown[subset].mean()),drawdown_95=float(np.quantile(drawdown[subset],.95)),
                         mean_length=float(data['lengths'][subset].mean()),
                         participation=float((data['raw'][subset,:,3]>0).sum()/data['lengths'][subset].sum())))
    return rows


def profit_before_alert(data, first):
    """Alert is before the round is dealt; alerted round profit is excluded."""
    include = np.arange(data['raw'].shape[1])[None,:] < first[:,None]
    return (data['raw'][:,:,6]*include).sum(1)


def solve_game(a):
    """Rows maximize, columns minimize. Return primal/dual distributions."""
    a = np.asarray(a,dtype=float)
    nr,nc = a.shape
    primal = linprog(np.r_[np.zeros(nr),-1.],A_ub=np.c_[-a.T,np.ones(nc)],b_ub=np.zeros(nc),
                     A_eq=np.r_[np.ones(nr),0.][None,:],b_eq=[1],bounds=[(0,None)]*nr+[(None,None)],method='highs')
    dual = linprog(np.r_[np.zeros(nc),1.],A_ub=np.c_[a,-np.ones(nr)],b_ub=np.zeros(nr),
                   A_eq=np.r_[np.ones(nc),0.][None,:],b_eq=[1],bounds=[(0,None)]*nc+[(None,None)],method='highs')
    if not primal.success or not dual.success:
        raise RuntimeError('Game LP failed')
    x,y = primal.x[:-1],dual.x[:-1]
    lower,upper = float(np.min(x@a)),float(np.max(a@y))
    return dict(player=x.tolist(),detector=y.tolist(),value=float(x@a@y),
                primal_dual_gap=upper-lower,pure_lower=float(a.min(1).max()),
                pure_upper=float(a.max(0).min()),matrix=a.tolist())
