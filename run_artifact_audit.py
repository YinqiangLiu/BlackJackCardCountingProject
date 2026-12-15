"""Fresh count-blind replay controls; thresholds are never retuned on them."""
import json
import numpy as np
import pandas as pd
from run_project import OUT,score_all,load_data,splits,subset
from blackjack.engine import generate_replay_controls
from blackjack.models import load_models
from blackjack.evaluation import alerts,grouped_mean_ci,calibrate,metrics


def main():
    data=generate_replay_controls(range(7000000,7000500))
    calibration=generate_replay_controls(range(8000000,8000500))
    core=load_data();core_test=subset(core,splits(core)['test']);del core
    thresholds=json.loads((OUT/'thresholds.json').read_text())
    rows=[]; stress=[]
    for seed in range(5):
        models=load_models(OUT/'models',seed)
        # Thresholds for each training seed are frozen core calibration values.
        dt=pd.read_csv(OUT/'detection.csv')
        th={name:(float(dt[(dt.model==name)&(dt.seed==seed)].threshold.iloc[0])
                  if name in ['xgboost','gru'] else thresholds[name]) for name in thresholds}
        calibration_scores=score_all(calibration,models)
        test_scores=score_all(core_test,models)
        for name,s in score_all(data,models).items():
            hit,_=alerts(s,data['lengths'],th[name])
            for pi,p in enumerate(data['policy_names']):
                use=data['policy_ids']==pi
                mean,lo,hi=grouped_mean_ci(hit[use],data['groups'][use])
                rows.append(dict(model=name,seed=seed,policy=str(p),false_alarm=mean,
                                 false_alarm_lo=lo,false_alarm_hi=hi))
            augmented=max(th[name],calibrate(calibration_scores[name],calibration['lengths'],calibration['labels']))
            m,_,_=metrics(test_scores[name],core_test,augmented)
            h,_=alerts(s,data['lengths'],augmented)
            replay_mean,replay_lo,replay_hi=grouped_mean_ci(h,data['groups'])
            stress.append(dict(model=name,seed=seed,augmented_threshold=augmented,core_detection=m['detection'],
                               core_false_alarm=m['false_alarm'],replay_false_alarm=replay_mean,
                               replay_false_alarm_lo=replay_lo,replay_false_alarm_hi=replay_hi))
    pd.DataFrame(rows).to_csv(OUT/'replay_false_alarms.csv',index=False)
    pd.DataFrame(stress).to_csv(OUT/'replay_augmented_calibration.csv',index=False)
    np.savez_compressed(OUT/'replay_controls.npz',**data)
    print(pd.DataFrame(rows).groupby('model').false_alarm.mean().to_string(),flush=True)


if __name__=='__main__':main()
