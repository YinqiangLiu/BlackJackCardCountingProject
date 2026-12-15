import numpy as np
from blackjack.engine import action,hand_value,play_round,make_shoes,generate,CORE_POLICIES,Policy
from blackjack.features import make_features,corrupt_observations
from blackjack.evaluation import calibrate,alerts,solve_game,profit_before_alert


def cards(*r):
    return np.array(r,dtype=np.int64)


def scripted(*r):
    return np.r_[cards(*r),np.full(250,10,dtype=np.int64)]


def test_shoe_conservation():
    shoes=make_shoes(3,3)
    assert shoes.shape==(3,312)
    for shoe in shoes:
        assert np.array_equal(np.bincount(shoe,minlength=11)[1:],np.r_[np.full(9,24),96])
        tags=np.where((shoe>=2)&(shoe<=6),1,np.where((shoe==1)|(shoe==10),-1,0))
        assert tags.sum()==0


def test_aces_and_basic_strategy():
    assert hand_value(cards(1,1,9),3)==(21,True)
    assert hand_value(cards(1,1,9,10),4)==(21,False)
    assert action(cards(8,8),2,10)==3
    assert action(cards(1,7),2,6)==2
    assert action(cards(6,5),2,1)==0
    assert action(cards(10,2),2,3)==0
    assert action(cards(4,4),2,5)==3


def test_natural_and_peek():
    # Deal order m1,b1,d-up,m2,b2,d-hole.
    r,_,e=play_round(scripted(1,10,10,10,7,9))
    assert r==1.5 and e==1
    r,ptr,e=play_round(scripted(1,10,1,10,7,10))
    assert r==0 and ptr==6 and e==1
    r,ptr,e=play_round(scripted(5,10,1,6,7,10))
    assert r==-1 and ptr==6 and e==1


def test_soft17_stands_and_double_accounting():
    r,ptr,e=play_round(scripted(10,10,1,8,7,6))
    assert r==1 and ptr==6 and e==1
    r,_,e=play_round(scripted(5,10,6,6,7,10,10,10))
    assert r==2 and e==2


def test_split_aces_not_natural():
    # Split aces receive T,T; dealer 6+T draws 5 -> ordinary pushes.
    r,_,e=play_round(scripted(1,10,6,1,7,10,10,10,5))
    assert r==0 and e==2


def test_four_split_hands_and_doubles():
    # 8s are re-split twice to reach four hands, then all double vs 6.
    r,_,e=play_round(scripted(8,10,6,8,7,10,8,8,3,10,3,10,3,10,3,10,10))
    assert e==8 and r==8


def test_causal_features_and_funding():
    d=generate([101,102],progress=False)
    valid=np.arange(200)[None,:]<d['lengths'][:,None]
    raw=d['raw']
    assert np.all(raw[:,:,4][valid]>8*raw[:,:,3][valid])
    x,seq,_,_=make_features(d)
    changed={k:v.copy() for k,v in d.items()}
    changed['raw'][:,:,6]+=12345 # Current and future returns never enter features.
    changed['raw'][:,:,8:]+=100
    xx,ss,_,_=make_features(changed)
    assert np.array_equal(x,xx) and np.array_equal(seq,ss)
    changed={k:v.copy() for k,v in d.items()}
    changed['raw'][:,100:,:6]=0
    xx,_,_,_=make_features(changed)
    assert np.array_equal(x[:,:100],xx[:,:100])
    a=d['raw'][0]
    for t in range(1,d['lengths'][0]):
        if a[t,7]!=a[t-1,7]:
            assert a[t,0]==0 and a[t,2]==6


def test_session_threshold_and_predeal_exclusion():
    s=np.zeros((199,30)); s[:,19]=np.arange(199)
    threshold=calibrate(s,np.full(199,30),np.zeros(199))
    hit,first=alerts(s,np.full(199,30),threshold)
    assert hit.sum()<=1
    d={'raw':np.zeros((1,3,11))}
    d['raw'][0,:,6]=[10,20,30]
    assert profit_before_alert(d,np.array([1]))[0]==10


def test_matching_pennies_lp():
    r=solve_game(np.array([[1.,-1.],[-1.,1.]]))
    assert abs(r['value'])<1e-8 and r['primal_dual_gap']<1e-8
    assert np.allclose(r['player'],[.5,.5])


def test_card_observation_corruption():
    d=generate([103],progress=False)
    clean=corrupt_observations(d,0.,4)
    assert np.array_equal(clean['raw'],d['raw'])
    missing=corrupt_observations(d,1.,4)
    valid=np.arange(200)[None,:]<d['lengths'][:,None]
    assert np.all(missing['raw'][:,:,0][valid]==0)
    assert np.all(missing['raw'][:,:,1][valid]==0)


def test_fixed_plan_never_uses_actual_count():
    from blackjack.engine import generate_replay_controls
    d=generate_replay_controls([104])
    assert np.all(d['labels']==0)
    valid=np.arange(200)[None,:]<d['lengths'][:,None]
    assert np.all(d['raw'][:,:,4][valid]>8*d['raw'][:,:,3][valid])
