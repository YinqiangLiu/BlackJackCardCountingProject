"""Six-deck S17 blackjack. All observations are timestamped before the wager.

Card values: ace=1, ranks 2..9 as written, all ten-valued ranks=10.
The dealer's hole card is revealed at round end even if all players bust,
as explicitly assumed in the proposal. No insurance or surrender.
"""
from dataclasses import dataclass, asdict
import numpy as np
from numba import njit

FIELDS = ['running_count', 'true_count', 'decks_remaining', 'wager',
          'bankroll_before', 'previous_return', 'net_profit', 'shoe_id',
          'low_cards_revealed', 'high_cards_revealed', 'neutral_cards_revealed']
RETURN_SUPPORT = np.arange(-8., 8.01, .5)


@dataclass(frozen=True)
class Policy:
    name: str
    kind: int = 4       # 0 fixed; 1 random; 2 outcome; 3 blind walk; 4 ramp; 5 Kelly; 6 replay
    label: int = 1
    noise: float = 0.
    delay: int = 0
    cap: float = 250.
    outcome: float = 0.
    entry: float = -99.
    scale: float = 1.
    sit_probability: float = 0.

    def vector(self):
        return np.array([self.kind, self.noise, self.delay, self.cap,
                         self.outcome, self.entry, self.scale,
                         self.sit_probability], dtype=np.float64)


CORE_POLICIES = [
    Policy('fixed', 0, 0), Policy('random', 1, 0),
    Policy('outcome', 2, 0), Policy('count_blind_walk', 3, 0),
    Policy('count_ramp'), Policy('count_noise', noise=25),
    Policy('count_delay', delay=2),
    Policy('count_mixed', noise=50, delay=1, outcome=25),
]


@njit(cache=True)
def hand_value(cards, n):
    total, aces = 0, 0
    for i in range(n):
        total += cards[i]
        aces += cards[i] == 1
    soft = aces > 0 and total + 10 <= 21
    return total + (10 if soft else 0), soft


@njit(cache=True)
def action(cards, n, up, can_split=True, can_double=True):
    """H=0, S=1, D=2, P=3. Total-dependent S17, DAS basic strategy."""
    total, soft = hand_value(cards, n)
    if n == 2 and can_split and cards[0] == cards[1]:
        p = cards[0]
        if p == 1 or p == 8:
            return 3
        if (p == 2 or p == 3 or p == 7) and 2 <= up <= 7:
            return 3
        if p == 4 and 5 <= up <= 6:
            return 3
        if p == 6 and 2 <= up <= 6:
            return 3
        if p == 9 and (2 <= up <= 6 or up == 8 or up == 9):
            return 3
    if soft:
        if n == 2 and can_double:
            if (total == 13 or total == 14) and 5 <= up <= 6:
                return 2
            if (total == 15 or total == 16) and 4 <= up <= 6:
                return 2
            if (total == 17 or total == 18) and 3 <= up <= 6:
                return 2
        if total >= 19 or (total == 18 and up in (2, 7, 8)):
            return 1
        return 0
    if n == 2 and can_double:
        if total == 9 and 3 <= up <= 6:
            return 2
        if total == 10 and 2 <= up <= 9:
            return 2
        if total == 11 and up != 1:
            return 2
    if total >= 17 or (total == 12 and 4 <= up <= 6) or (13 <= total <= 16 and 2 <= up <= 6):
        return 1
    return 0


@njit(cache=True)
def play_hands(shoe, ptr, first, up):
    hands = np.zeros((4, 24), dtype=np.int64)
    lengths = np.zeros(4, dtype=np.int64)
    stakes = np.ones(4, dtype=np.float64)
    ace_split = np.zeros(4, dtype=np.int64)
    hands[0, :2] = first
    lengths[0] = 2
    nh, h = 1, 0
    while h < nh:
        if lengths[h] == 1:
            hands[h, 1] = shoe[ptr]
            ptr += 1
            lengths[h] = 2
        if ace_split[h]:
            h += 1
            continue
        while True:
            a = action(hands[h], lengths[h], up, nh < 4, lengths[h] == 2)
            if a == 1:
                break
            if a == 3:
                rank = hands[h, 0]
                hands[nh, 0] = rank
                lengths[nh] = 1
                lengths[h] = 1
                if rank == 1:
                    ace_split[h] = 1
                    ace_split[nh] = 1
                nh += 1
                hands[h, 1] = shoe[ptr]
                ptr += 1
                lengths[h] = 2
                if rank == 1:
                    break
                continue
            hands[h, lengths[h]] = shoe[ptr]
            ptr += 1
            lengths[h] += 1
            if a == 2:
                stakes[h] = 2.
                break
            total, _ = hand_value(hands[h], lengths[h])
            if total >= 21:
                break
        h += 1
    totals = np.zeros(4, dtype=np.int64)
    for h in range(nh):
        totals[h], _ = hand_value(hands[h], lengths[h])
    return totals, stakes, nh, ptr


@njit(cache=True)
def play_round(shoe, ptr=0, monitored=True):
    """Return monitored net R per initial dollar, new pointer and exposure.

    The background player is always present with unlimited funds. For the
    monitored player, exposure counts total initial, split and double wagers.
    """
    m, bg = np.zeros(2, np.int64), np.zeros(2, np.int64)
    dealer = np.zeros(24, np.int64)
    for k in range(2):
        if monitored:
            m[k] = shoe[ptr]
            ptr += 1
        bg[k] = shoe[ptr]
        ptr += 1
        dealer[k] = shoe[ptr]
        ptr += 1
    up = dealer[0]
    dtotal, _ = hand_value(dealer, 2)
    mt, _ = hand_value(m, 2)
    bt, _ = hand_value(bg, 2)
    mnat = monitored and mt == 21
    bnat = bt == 21
    if dtotal == 21:       # US peek: no doubling/splitting before resolution.
        return (0. if mnat or not monitored else -1.), ptr, (1. if monitored else 0.)
    totals, stakes, nh = np.zeros(4, np.int64), np.ones(4), 0
    if monitored and not mnat:
        totals, stakes, nh, ptr = play_hands(shoe, ptr, m, up)
    bg_live = False
    if not bnat:
        btot, _, bn, ptr = play_hands(shoe, ptr, bg, up)
        for h in range(bn):
            bg_live = bg_live or btot[h] <= 21
    m_live = False
    for h in range(nh):
        m_live = m_live or totals[h] <= 21
    dn = 2
    if m_live or bg_live:
        while dtotal < 17:
            dealer[dn] = shoe[ptr]
            ptr += 1
            dn += 1
            dtotal, _ = hand_value(dealer, dn)
    if not monitored:
        return 0., ptr, 0.
    if mnat:
        return 1.5, ptr, 1.
    net, exposure = 0., 0.
    for h in range(nh):
        exposure += stakes[h]
        if totals[h] > 21:
            net -= stakes[h]
        elif dtotal > 21 or totals[h] > dtotal:
            net += stakes[h]
        elif totals[h] < dtotal:
            net -= stakes[h]
    return net, ptr, exposure


def make_shoes(seed, n=24):
    rng = np.random.default_rng(seed)
    deck = np.tile(np.array([1,2,3,4,5,6,7,8,9,10,10,10,10], dtype=np.int64), 24)
    return np.stack([rng.permutation(deck) for _ in range(n)])


@njit(cache=True)
def kelly_bet(tc, bankroll, probs, fractions, cap):
    k = min(12, max(0, int(np.floor(tc)) + 6))
    maxbet = min(cap, 5. * np.floor((bankroll - 1e-7) / 40.))
    if maxbet < 25:
        return 0.
    target = fractions[k] * bankroll
    low = min(maxbet, max(25., 5. * np.floor(target / 5.)))
    high = min(maxbet, low + 5.)
    best, growth = 0., 0.
    for b in (low, high):
        g = 0.
        for j in range(33):
            g += probs[k, j] * np.log1p(b / bankroll * (-8. + .5*j))
        if g > growth:
            best, growth = b, g
    return best


@njit(cache=True)
def simulate_one(shoes, randoms, policy, bankroll, horizon, probs, fractions):
    raw = np.zeros((horizon, 11), dtype=np.float32)
    ptr, shoe_id, rc, last_shuffle = 0, 0, 0, 0
    count_history = np.zeros(horizon)
    prev_ret, prev_bet, walk = 0., 25., 0.
    stopped, length = False, horizon
    for t in range(horizon):
        if bankroll <= 200.:   # Strict B > 8 * minimum wager.
            stopped, length = True, t
            break
        if ptr >= 234:
            shoe_id += 1
            ptr, rc, last_shuffle = 0, 0, t
        if shoe_id >= len(shoes):
            raise ValueError('Increase the number of pre-generated shoes')
        tc = rc / ((312-ptr)/52.)
        count_history[t] = tc
        decks = (312-ptr)/52.
        kind, noise, delay, cap, response, entry, scale, psit = policy
        delayed = count_history[max(last_shuffle, t-int(delay))]
        u = randoms[t]
        walk = min(5.,max(-3., walk + (1. if u[2] > .5 else -1.)))
        if kind == 0:
            proposed = 25. + 25. * int(randoms[0, 3] * 4)
        elif kind == 1:
            proposed = 25. + 25. * int(u[0] * 5)
        elif kind == 2:
            proposed = min(125.,max(25.,prev_bet + 25.*np.sign(prev_ret)))
        elif kind == 3:
            proposed = 25. + 25.*max(0., walk)
        elif kind == 5:
            proposed = kelly_bet(delayed, bankroll, probs, fractions, cap)
        elif kind == 6:
            proposed = randoms[t,4]
        else:
            proposed = 25. + 25.*max(0., np.floor(delayed))
        if kind >= 4 and delayed < entry:
            proposed = 0.
        if proposed > 0:
            proposed = scale*proposed + noise*(2*u[0]-1) + response*np.sign(prev_ret)
            proposed = max(25., 5.*np.round(proposed/5.))
        if u[1] < psit:
            proposed = 0.
        affordable = 5.*np.floor((bankroll-1e-7)/40.)
        bet = min(cap, affordable, proposed)
        raw[t, 0] = rc
        raw[t, 1] = tc
        raw[t, 2] = decks
        raw[t, 3] = bet
        raw[t, 4] = bankroll
        raw[t, 5] = prev_ret
        raw[t, 7] = shoe_id
        start = ptr
        ret, ptr, exposure = play_round(shoes[shoe_id], ptr, bet > 0)
        if ptr > 312:
            raise ValueError('Shoe exhausted within a round')
        if exposure > 8.:
            raise ValueError('Funding bound exceeded')
        low, high, neutral = 0, 0, 0
        for c in shoes[shoe_id, start:ptr]:
            if 2 <= c <= 6:
                low += 1
            elif c == 1 or c == 10:
                high += 1
            else:
                neutral += 1
        rc += low-high
        net = bet*ret
        bankroll += net
        if bankroll <= 0:
            raise ValueError('Positive-wealth funding invariant failed')
        raw[t, 6] = net
        raw[t, 8] = low
        raw[t, 9] = high
        raw[t, 10] = neutral
        prev_ret, prev_bet = ret, (bet if bet > 0 else prev_bet)
    return raw, length, stopped


def generate(groups, policies=CORE_POLICIES, bankroll=1000., horizon=200,
             probs=None, fractions=None, progress=True):
    if probs is None:
        probs = np.ones((13, 33))/33
        fractions = np.zeros(13)
    n = len(groups)*len(policies)
    raw = np.zeros((n, horizon, 11), dtype=np.float32)
    lengths, stop = np.zeros(n, np.int32), np.zeros(n, bool)
    group_ids, labels, policy_ids = np.zeros(n, np.int64), np.zeros(n, np.int8), np.zeros(n, np.int16)
    i = 0
    for gi, seed in enumerate(groups):
        shoes = make_shoes(int(seed))
        # Separate stream means policy randomness never changes shoe shuffles.
        randoms = np.random.default_rng(int(seed)+918273).random((horizon, 4))
        for pi, p in enumerate(policies):
            raw[i], lengths[i], stop[i] = simulate_one(shoes, randoms, p.vector(), bankroll, horizon, probs, fractions)
            group_ids[i], labels[i], policy_ids[i] = seed, p.label, pi
            i += 1
        if progress and (gi+1) % 250 == 0:
            print(f'  simulated {gi+1}/{len(groups)} seed groups', flush=True)
    return dict(raw=raw, lengths=lengths, stop=stop, groups=group_ids,
                labels=labels, policy_ids=policy_ids,
                policy_names=np.array([p.name for p in policies]))


def generate_replay_controls(groups, horizon=200, bankroll=1000.):
    """Count-blind wager plans from independent shadow sessions.

    The plan is selected before the actual session and never observes actual
    cards or outcomes. Funding is enforced on the actual bankroll. If the
    shadow session stops, its last wager is carried forward in the plan.
    This is an adversarial negative-control distribution, not the core null.
    """
    policies=CORE_POLICIES[4:]
    n=len(groups)*4
    raw=np.zeros((n,horizon,11),np.float32)
    lengths=np.zeros(n,np.int32);stop=np.zeros(n,bool)
    ids=np.repeat(np.array(groups),4)
    pi=np.tile(np.arange(4),len(groups))
    probs=np.ones((13,33))/33; fractions=np.zeros(13)
    for gi,seed in enumerate(groups):
        shoes=make_shoes(int(seed))
        shadow=make_shoes(int(seed)+19000000)
        randoms=np.random.default_rng(int(seed)+8111).random((horizon,5))
        for j,p in enumerate(policies):
            plan,ln,_=simulate_one(shadow,randoms[:,:4].copy(),p.vector(),bankroll,horizon,probs,fractions)
            schedule=plan[:,3].copy()
            if ln<horizon:
                schedule[ln:]=schedule[max(0,ln-1)]
            randoms[:,4]=schedule
            replay=Policy('replay',kind=6,label=0,cap=p.cap)
            i=4*gi+j
            raw[i],lengths[i],stop[i]=simulate_one(shoes,randoms,replay.vector(),bankroll,horizon,probs,fractions)
    return dict(raw=raw,lengths=lengths,stop=stop,groups=ids,labels=np.zeros(n,np.int8),
                policy_ids=pi,policy_names=np.array(['replay_'+p.name for p in policies]))


@njit(cache=True)
def _return_hist(shoes):
    hist = np.zeros((13, 33), np.int64)
    exposure_sum, rounds, net, net2 = 0., 0, 0., 0.
    for shoe in shoes:
        ptr, rc = 0, 0
        while ptr < 234:
            tc = rc/((312-ptr)/52.)
            k = min(12, max(0, int(np.floor(tc))+6))
            start = ptr
            r, ptr, exposure = play_round(shoe, ptr, True)
            hist[k, int(np.round(2*(r+8)))] += 1
            rounds += 1
            net += r
            net2 += r*r
            exposure_sum += exposure
            for c in shoe[start:ptr]:
                if 2 <= c <= 6:
                    rc += 1
                elif c == 1 or c == 10:
                    rc -= 1
    return hist, rounds, net, net2, exposure_sum


def estimate_returns(n_shoes=60000, seed=771001):
    """Independent rollouts. No training/validation/test cards are reused."""
    from scipy.optimize import brentq
    hist = np.zeros((13, 33), np.int64)
    totals = np.zeros(4)
    for start in range(0, n_shoes, 2000):
        h, n, a, b, e = _return_hist(make_shoes(seed+start, min(2000, n_shoes-start)))
        hist += h
        totals += n, a, b, e
    # Weak empirical-Bayes regularization; explicitly reported, not an assumed edge.
    pooled = hist.sum(0)/hist.sum()
    probs = (hist + 200*pooled)/(hist.sum(1, keepdims=True)+200)
    fractions = np.zeros(13)
    r = RETURN_SUPPORT
    for k, p in enumerate(probs):
        derivative = lambda f: np.sum(p*r/(1+f*r))
        if derivative(0) > 0:
            fractions[k] = (.124999 if derivative(.124999) >= 0
                            else brentq(derivative, 0, .124999))
    n, a, b, e = totals
    sanity = dict(rounds=int(n), flat_mean=float(a/n),
                  flat_se=float(np.sqrt((b/n-(a/n)**2)/n)),
                  exposure_per_round=float(e/n), n_shoes=n_shoes)
    return dict(hist=hist, probs=probs, fractions=fractions,
                support=r, **sanity)
