"""Fresh payoff uncertainty and paired checks of profit-retention constraints."""
import json
import numpy as np
import pandas as pd
from scipy.stats import beta
from run_project import OUT,load_data,subset,score_all,dump
from blackjack.models import load_models
from blackjack.evaluation import alerts,profit_before_alert,grouped_mean_ci


def main():
    models=load_models(OUT/'models',0)
    games=json.loads((OUT/'games.json').read_text())
    selections=json.loads((OUT/'strategy_selection.json').read_text())
    uncertainty={};checks=[]
    for bankroll in [1000,10000]:
        data=load_data(f'adaptation_{bankroll}_test.npz')
        th=json.loads((OUT/f'strategy_thresholds_{bankroll}.json').read_text())
        n=len(np.unique(data['groups']));names=data['policy_names'].tolist()
        sample=np.zeros((len(names),n,len(th)),np.float32)
        profits=np.zeros((len(names),n),np.float32)
        for pi,name in enumerate(names):
            part=subset(data,data['policy_ids']==pi)
            profits[pi]=part['raw'][:,:,6].sum(1)
            for ji,(det,s) in enumerate(score_all(part,models).items()):
                _,first=alerts(s,part['lengths'],th[det])
                sample[pi,:,ji]=profit_before_alert(part,first)
        np.savez_compressed(OUT/f'payoff_samples_{bankroll}_test.npz',payoffs=sample,
                            policies=np.array(names),detectors=np.array(list(th)),profits=profits)
        game=games[str(bankroll)]
        if 'matrix' in game:
            eligible=[names.index(p) for p in game['policies']]
            a=sample[eligible]
            assert np.allclose(a.mean(1),np.array(game['test_matrix']),atol=1e-5)
            x=np.array(game['player']);y=np.array(game['detector'])
            row=np.einsum('pnd,d->pn',a,y)
            col=np.einsum('p,pnd->nd',x,a)
            value=np.einsum('p,pn->n',x,row)
            mean,lo,hi=grouped_mean_ci(value,np.arange(n),n_boot=2000)
            rng=np.random.default_rng(450)
            gaps=[]
            for _ in range(1000):
                ids=rng.integers(0,n,n)
                gaps.append(float(row[:,ids].mean(1).max()-col[ids].mean(0).min()))
            uncertainty[str(bankroll)]=dict(fresh_value=mean,fresh_value_lo=lo,fresh_value_hi=hi,
                bootstrap_gap_low=float(np.quantile(gaps,.025)),bootstrap_gap_high=float(np.quantile(gaps,.975)),
                note='Gap bootstrap is a resampling sensitivity range, not a uniform population equilibrium certificate.')
        ref=profits[names.index('kelly_n0_d0_c500')]
        for selection in selections:
            if selection['bankroll']!=bankroll or not selection['selected_policy']:
                continue
            pi=names.index(selection['selected_policy']);q=selection['q']
            mean,lo,hi=grouped_mean_ci(profits[pi]-q*ref,np.arange(n))
            checks.append(dict(bankroll=bankroll,q=q,detector=selection['detector'],policy=names[pi],
                               retention_difference=mean,retention_difference_lo=lo,retention_difference_hi=hi,
                               point_retention=float(profits[pi].mean()/ref.mean())))
        # Update exact binomial stopping intervals in already-computed summaries.
        for split in ['validation','test']:
            path=OUT/f'adaptation_{bankroll}_{split}.csv';df=pd.read_csv(path)
            for i,r in df.iterrows():
                nn=int(r.n);k=int(round(r.stop_probability*nn))
                df.loc[i,'stop_lo']=0 if k==0 else beta.ppf(.025,k,nn-k+1)
                df.loc[i,'stop_hi']=1 if k==nn else beta.ppf(.975,k+1,nn-k)
            df.to_csv(path,index=False)
            by_name={r['policy']:r for r in df.to_dict('records')}
            for selection in selections:
                if selection['bankroll']!=bankroll:continue
                if split=='validation':
                    selection['reference_validation']=by_name['kelly_n0_d0_c500']
                elif selection['selected_policy']:
                    selection['test']=by_name[selection['selected_policy']]
        del data
    pd.DataFrame(checks).to_csv(OUT/'profit_retention_checks.csv',index=False)
    dump('game_uncertainty.json',uncertainty)
    dump('strategy_selection.json',selections)
    print(uncertainty,flush=True)


if __name__=='__main__':main()
