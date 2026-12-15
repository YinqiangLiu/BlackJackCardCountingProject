"""Run each stage independently; completed stages can be resumed safely.

Example: python run_project.py --stage all
"""
import argparse
import json
import time
import platform
from pathlib import Path
import numpy as np
import pandas as pd
from blackjack.engine import generate,estimate_returns,CORE_POLICIES,Policy
from blackjack.features import make_features,corrupt_observations
from blackjack.models import fit_xgb,predict_xgb,fit_gru,predict_gru,load_models
from blackjack.evaluation import (calibrate,metrics,alerts,session_max,policy_summary,
                                  profit_before_alert,solve_game,grouped_mean_ci)

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'


def dump(name,value):
    def default(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    (OUT/name).write_text(json.dumps(value,indent=2,default=default,allow_nan=False))


def load_data(name='core.npz'):
    with np.load(OUT/name,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def subset(data,mask):
    return {k:(v[mask] if k!='policy_names' else v) for k,v in data.items()}


def splits(data):
    groups=np.sort(np.unique(data['groups']))
    rng=np.random.default_rng(6802026);rng.shuffle(groups)
    n=len(groups); a=int(.6*n); b=int(.7*n);c=int(.8*n)
    result={name:np.isin(data['groups'],ids) for name,ids in
            [('train',groups[:a]),('tune',groups[a:b]),('calibration',groups[b:c]),('test',groups[c:])]}
    ids={name:np.unique(data['groups'][m]).tolist() for name,m in result.items()}
    for k,m in result.items():
        assert all(not set(ids[k])&set(ids[j]) for j in result if j!=k)
    dump('splits.json',ids)
    return result


def prepare(args):
    OUT.mkdir(exist_ok=True)
    if not (OUT/'return_model.npz').exists():
        print('Independent return model',flush=True)
        r=estimate_returns(args.rollout_shoes)
        np.savez_compressed(OUT/'return_model.npz',**r)
        dump('return_model_summary.json',{k:v for k,v in r.items() if not isinstance(v,np.ndarray)})
        pd.DataFrame(dict(count_bin=range(-6,7),n=r['hist'].sum(1),
                          edge=r['probs']@r['support'],kelly_fraction=r['fractions'])).to_csv(OUT/'count_edges.csv',index=False)
        print('Flat-bet validation', {k:v for k,v in r.items() if not isinstance(v,np.ndarray)},flush=True)
    if not (OUT/'core.npz').exists():
        print('Core dataset',flush=True)
        data=generate(range(1000000,1000000+args.groups))
        np.savez_compressed(OUT/'core.npz',**data)
    data=load_data(); masks=splits(data)
    dump('dataset_summary.json',dict(sessions=len(data['labels']),table_rounds=int(data['lengths'].sum()),
          horizon=data['raw'].shape[1],split_sessions={k:int(v.sum()) for k,v in masks.items()},
          class_counts=np.bincount(data['labels']),policy_names=data['policy_names'],
          initial_bankroll=1000,seed_groups=args.groups))
    pd.DataFrame(policy_summary(data)).to_csv(OUT/'core_policy_summary.csv',index=False)


def detection(args):
    data=load_data(); masks=splits(data);test=subset(data,masks['test'])
    x,seq,base,names=make_features(data)
    dump('feature_names.json',names)
    rows=[];predictions={};thresholds={}; training={}
    cal=masks['calibration']
    for name,scores in base.items():
        threshold=calibrate(scores[cal],data['lengths'][cal],data['labels'][cal])
        m,_,_=metrics(scores[masks['test']],test,threshold)
        rows.append(dict(model=name,seed=-1,**m));predictions[name]=scores[masks['test']]
        thresholds[name]=threshold
    for seed in range(args.seeds):
        print(f'Fitting XGBoost seed {seed}',flush=True)
        model,info=fit_xgb(x,data,masks,seed,OUT/'models')
        scores=predict_xgb(model,x)
        threshold=calibrate(scores[cal],data['lengths'][cal],data['labels'][cal])
        m,_,_=metrics(scores[masks['test']],test,threshold)
        rows.append(dict(model='xgboost',seed=seed,**m));training[f'xgboost_{seed}']=info
        print('  XGBoost',m,flush=True)
        print(f'Fitting GRU seed {seed}',flush=True)
        bundle,history=fit_gru(x,data,masks,seed,OUT/'models',args.epochs)
        gs=predict_gru(bundle,x)
        gth=calibrate(gs[cal],data['lengths'][cal],data['labels'][cal])
        gm,_,_=metrics(gs[masks['test']],test,gth)
        rows.append(dict(model='gru',seed=seed,**gm));training[f'gru_{seed}']=history
        print('  GRU',gm,flush=True)
        if seed==0:
            predictions['xgboost']=scores[masks['test']];thresholds['xgboost']=threshold
            predictions['gru']=gs[masks['test']];thresholds['gru']=gth
        pd.DataFrame(rows).to_csv(OUT/'detection.csv',index=False)
        dump('training.json',training)
        dump('thresholds.json',thresholds)
    np.savez_compressed(OUT/'test_scores.npz',**predictions,labels=test['labels'],
                        lengths=test['lengths'],groups=test['groups'],policy_ids=test['policy_ids'])
    # Ablations use all five training seeds and separately recalibrated thresholds.
    ablations=[]
    for name,kw in [('no_count',dict(remove_count=True)),('no_outcome',dict(remove_outcome=True)),
                    ('no_temporal',dict(temporal=False))]:
        xx,_,_,_=make_features(data,**kw)
        for seed in range(args.seeds):
            model,_=fit_xgb(xx,data,masks,seed,OUT/'models',tag=f'xgboost_{name}')
            scores=predict_xgb(model,xx)
            th=calibrate(scores[cal],data['lengths'][cal],data['labels'][cal])
            m,_,_=metrics(scores[masks['test']],test,th)
            ablations.append(dict(ablation=name,seed=seed,**m))
        pd.DataFrame(ablations).to_csv(OUT/'ablations.csv',index=False)


def score_all(data,models):
    result={}
    for i in range(0,len(data['labels']),512):
        batch=subset(data,slice(i,i+512))
        x,_,base,_=make_features(batch)
        base['xgboost']=predict_xgb(models[0],x)
        base['gru']=predict_gru(models[1],x)
        for name,s in base.items():
            if name not in result:
                result[name]=np.empty(data['raw'].shape[:2],np.float32)
            result[name][i:i+512]=s
    return result


def heldout_and_robustness(args):
    data=load_data(); masks=splits(data); test=subset(data,masks['test'])
    thresholds=json.loads((OUT/'thresholds.json').read_text())
    models=load_models(OUT/'models',0)
    policies=[Policy('unseen_delay5',delay=5),Policy('unseen_noise100',noise=100),
              Policy('unseen_capped50',cap=50),Policy('unseen_outcome75',outcome=75),
              Policy('unseen_count_entry',entry=1)]
    hold=generate(range(2000000,2000000+args.extra_groups),policies,progress=False)
    np.savez_compressed(OUT/'heldout.npz',**hold)
    rows=[]
    for name,s in score_all(hold,models).items():
        hit,first=alerts(s,hold['lengths'],thresholds[name])
        for pi,p in enumerate(policies):
            use=hold['policy_ids']==pi
            m,lo,hi=grouped_mean_ci(hit[use],hold['groups'][use])
            rows.append(dict(model=name,policy=p.name,detection=m,detection_lo=lo,detection_hi=hi,n=int(use.sum())))
    pd.DataFrame(rows).to_csv(OUT/'heldout_detection.csv',index=False)
    rows=[]
    for mode in ['missing','incorrect']:
        for p in [.05,.10]:
            corrupt=corrupt_observations(test,p,1337,mode)
            for name,s in score_all(corrupt,models).items():
                m,_,_=metrics(s,corrupt,thresholds[name])
                rows.append(dict(corruption=mode,probability=p,model=name,seed=0,**m))
    pd.DataFrame(rows).to_csv(OUT/'robustness.csv',index=False)


def adaptation_policies():
    result=[]
    for noise in [0,25,75]:
        for delay in [0,2]:
            for cap in [100,500]:
                result.append(Policy(f'kelly_n{noise}_d{delay}_c{cap}',kind=5,noise=noise,delay=delay,cap=cap))
    result.extend([Policy('ramp_entry1',entry=1),Policy('ramp_entry2',entry=2),
                   Policy('ramp_entry3',entry=3),Policy('kelly_half',kind=5,scale=.5,cap=500),
                   Policy('kelly_outcome25',kind=5,outcome=25,cap=500)])
    return result


def strategy(args):
    with np.load(OUT/'return_model.npz') as f:
        probs, fractions=f['probs'],f['fractions']
    policies=adaptation_policies();models=load_models(OUT/'models',0)
    thresholds=json.loads((OUT/'thresholds.json').read_text())
    games={}; selections=[]
    for bankroll in [1000,10000]:
        # Recalibrate on count-blind players at each bankroll. The models stay
        # fixed; the $10,000 case is a distribution-shift sensitivity analysis.
        calibration=generate(range(5000000,5000000+500),CORE_POLICIES[:4],bankroll,progress=False)
        negative_test=generate(range(6000000,6000000+1000),CORE_POLICIES[:4],bankroll,progress=False)
        calibration_scores=score_all(calibration,models)
        negative_scores=score_all(negative_test,models)
        checks=[]
        for name,s in calibration_scores.items():
            thresholds[name]=calibrate(s,calibration['lengths'],calibration['labels'])
            mm,_,_=metrics(negative_scores[name],negative_test,thresholds[name])
            checks.append(dict(bankroll=bankroll,model=name,**mm))
        pd.DataFrame(checks).to_csv(OUT/f'strategy_false_alarms_{bankroll}.csv',index=False)
        dump(f'strategy_thresholds_{bankroll}.json',thresholds)
        print(f'Adaptation validation, bankroll {bankroll}',flush=True)
        summaries={}
        for split,start in [('validation',3000000),('test',4000000)]:
            d=generate(range(start,start+args.strategy_groups),policies,bankroll,
                       probs=probs,fractions=fractions,progress=False)
            rows=policy_summary(d)
            payoff_samples=np.zeros((len(policies),args.strategy_groups,len(thresholds)),np.float32)
            for pi,row in enumerate(rows):
                part=subset(d,d['policy_ids']==pi)
                for ji,(name,s) in enumerate(score_all(part,models).items()):
                    hit,first=alerts(s,part['lengths'],thresholds[name])
                    pre=profit_before_alert(part,first)
                    row[f'detect_{name}']=float(hit.mean())
                    row[f'prealert_profit_{name}']=float(pre.mean())
                    _,lo,hi=grouped_mean_ci(pre,part['groups'])
                    row[f'prealert_profit_{name}_lo']=lo
                    row[f'prealert_profit_{name}_hi']=hi
                    payoff_samples[pi,:,ji]=pre
            summaries[split]=rows
            pd.DataFrame(rows).to_csv(OUT/f'adaptation_{bankroll}_{split}.csv',index=False)
            np.savez_compressed(OUT/f'payoff_samples_{bankroll}_{split}.npz',payoffs=payoff_samples,
                                policies=np.array([p.name for p in policies]),detectors=np.array(list(thresholds)))
            if split=='test':
                np.savez_compressed(OUT/f'adaptation_{bankroll}_test.npz',**d)
            del d,part
        # Reference policy fixed before examining validation/test profit estimates.
        reference_name='kelly_n0_d0_c500'
        ref=next(r for r in summaries['validation'] if r['policy']==reference_name)
        for q in [.5,.75,.9]:
            feasible=[r for r in summaries['validation'] if ref['profit_lo']>0 and r['profit_lo']>0
                      and r['profit']>=q*ref['profit'] and r['stop_probability']<=.10]
            for detector in thresholds:
                selected=min(feasible,key=lambda r:r[f'detect_{detector}']) if feasible else None
                testrow=next((r for r in summaries['test'] if selected and r['policy']==selected['policy']),None)
                selections.append(dict(bankroll=bankroll,q=q,detector=detector,
                  reference_validation=ref,feasible_count=len(feasible),
                  selected_policy=selected['policy'] if selected else None,test=testrow))
        # RQ3 uses q=.5 feasible policies selected only on validation.
        feasible=[r for r in summaries['validation'] if ref['profit_lo']>0 and r['profit_lo']>0
                  and r['profit']>=.5*ref['profit'] and r['stop_probability']<=.10]
        if feasible:
            detector_names=list(thresholds)
            a=np.array([[r[f'prealert_profit_{j}'] for j in detector_names] for r in feasible])
            game=solve_game(a)
            lookup={r['policy']:r for r in summaries['test']}
            fresh=np.array([[lookup[r['policy']][f'prealert_profit_{j}'] for j in detector_names] for r in feasible])
            x,y=np.array(game['player']),np.array(game['detector'])
            game.update(policies=[r['policy'] for r in feasible],detectors=detector_names,
                        test_matrix=fresh.tolist(),test_value=float(x@fresh@y),
                        fresh_best_response_gap=float(np.max(fresh@y)-np.min(x@fresh)),
                        test_feasibility=[dict(policy=r['policy'],profit_lower=lookup[r['policy']]['profit_lo'],
                                              stop_probability=lookup[r['policy']]['stop_probability']) for r in feasible])
            games[str(bankroll)]=game
        else:
            games[str(bankroll)]=dict(status='No validation-qualified profitable reference/policy set. No feasible game claimed.',reference=ref)
    dump('strategy_selection.json',selections);dump('games.json',games)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['all','prepare','detection','robustness','strategy'],default='all')
    p.add_argument('--groups',type=int,default=2500)
    p.add_argument('--seeds',type=int,default=5)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--rollout-shoes',type=int,default=60000)
    p.add_argument('--extra-groups',type=int,default=500)
    p.add_argument('--strategy-groups',type=int,default=3000)
    args=p.parse_args();start=time.time()
    for name,fn in [('prepare',prepare),('detection',detection),('robustness',heldout_and_robustness),('strategy',strategy)]:
        if args.stage in ['all',name]:
            fn(args)
    print(f'Finished {args.stage} in {time.time()-start:.1f}s',flush=True)


if __name__=='__main__':
    main()
