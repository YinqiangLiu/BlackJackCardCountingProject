"""Causal prefix features. Only FIELDS[0:6] are predictor inputs."""
import numpy as np


def shift(a, lag):
    z = np.zeros_like(a)
    if lag == 0:
        return a.copy()
    z[:, lag:] = a[:, :-lag]
    return z


def moments(a, window=None):
    s = np.cumsum(a, axis=1, dtype=np.float64)
    n = np.arange(1, a.shape[1]+1, dtype=float)[None, :]
    if window:
        s[:, window:] -= s[:, :-window].copy()
        n = np.minimum(n, window)
    return s, n


def correlation(a, b, window=None, lag=0):
    if lag:
        a = shift(a, lag)
        b = b.copy()
        b[:, :lag] = 0.
    sa, n = moments(a, window)
    sb, _ = moments(b, window)
    saa, _ = moments(a*a, window)
    sbb, _ = moments(b*b, window)
    sab, _ = moments(a*b, window)
    if lag and window is None:
        n = np.maximum(1, n-lag)
    cov = sab-sa*sb/n
    va, vb = saa-sa*sa/n, sbb-sb*sb/n
    denom = np.sqrt(np.maximum(0, va)*np.maximum(0, vb))
    out = np.zeros_like(cov, dtype=np.float32)
    np.divide(cov, denom, out=out, where=denom>1e-8)
    return np.clip(out, -1, 1)


def make_features(data, remove_count=False, remove_outcome=False, temporal=True):
    raw = data['raw']
    n, t, _ = raw.shape
    rc, tc, decks, bet, bank, outcome = [raw[:, :, j].copy() for j in range(6)]
    if remove_count:
        rc[:] = 0
        tc[:] = 0
    if remove_outcome:
        outcome[:] = 0
    seq = np.stack([rc/20, tc/5, decks/6, bet/125, bank/1000,
                    outcome/2, shift(bet,1)/125,
                    np.broadcast_to(np.arange(1,t+1)[None,:]/t,(n,t))], axis=-1).astype(np.float32)
    names = ['running_count','true_count','decks','wager','bankroll','previous_return',
             'previous_wager','round_fraction']
    pieces = [seq]
    baselines = {}
    if temporal:
        baselines['running_correlation'] = correlation(rc, bet)
        baselines['true_correlation'] = correlation(tc, bet)
        lagged = [correlation(tc, bet, lag=i) for i in range(1,4)]
        baselines['lagged_correlation'] = np.maximum.reduce([baselines['true_correlation'], *lagged])
        cxz, cyz = correlation(tc,outcome), correlation(bet,outcome)
        denom = np.sqrt(np.maximum(1e-6, (1-cxz**2)*(1-cyz**2)))
        partial = np.clip((baselines['true_correlation']-cxz*cyz)/denom,-1,1)
        baselines['outcome_adjusted'] = partial
        extra = [baselines['running_correlation'], baselines['true_correlation'],
                 *lagged, partial, correlation(tc,bet,window=20),
                 correlation(tc,bet,window=50)]
        extra_names = ['corr_running','corr_true','corr_lag1','corr_lag2','corr_lag3',
                       'partial_corr_outcome','corr_20','corr_50']
        for a, label in [(bet/125,'wager'),(tc/5,'count'),(outcome/2,'outcome')]:
            for w in [20,50]:
                s, nn = moments(a,w)
                ss, _ = moments(a*a,w)
                mean = s/nn
                extra.extend([mean, np.sqrt(np.maximum(0, ss/nn-mean**2))])
                extra_names.extend([f'{label}_mean_{w}', f'{label}_sd_{w}'])
        extra.append(moments((bet>0).astype(float))[0]/np.arange(1,t+1)[None,:])
        extra_names.append('participation_rate')
        pieces.append(np.stack(extra,-1).astype(np.float32))
        names.extend(extra_names)
    x = np.concatenate(pieces,-1)
    mask = np.arange(t)[None,:] < data['lengths'][:,None]
    x[~mask] = 0
    seq[~mask] = 0
    assert np.all(np.isfinite(x))
    return x, seq, baselines, names


def corrupt_observations(data, probability, seed, mode='missing'):
    """Corrupt individual observed Hi-Lo tags, retaining the true bettor count.

    Missing cards contribute zero. Incorrect cards receive a uniformly random
    tag from {-1,0,+1}; it may coincidentally equal the true tag. Deck depletion
    remains known (a separate assumption). Errors reset at each shuffle.
    """
    out = {k:v.copy() for k,v in data.items()}
    if probability == 0:
        return out
    if not 0 <= probability <= 1:
        raise ValueError('Corruption probability must lie in [0,1]')
    raw = out['raw']
    rng = np.random.default_rng(seed)
    for i in range(len(raw)):
        error, previous_shoe = 0, -1
        for t in range(int(out['lengths'][i])):
            if raw[i,t,7] != previous_shoe:
                error, previous_shoe = 0, raw[i,t,7]
            raw[i,t,0] += error
            raw[i,t,1] = raw[i,t,0]/raw[i,t,2]
            for field, tag in [(8,1),(9,-1),(10,0)]:
                m = rng.binomial(int(raw[i,t,field]), probability)
                error -= m*tag
                if mode == 'incorrect' and m:
                    error += int(rng.choice(np.array([-1,0,1]),size=m).sum())
    return out
