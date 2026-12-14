"""Evaluate two scoring moments on player-disjoint chronological cohorts."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from simulate import simulate


def features(moment: int) -> list[str]:
    if moment not in (1, 3):
        raise ValueError('moment must be 1 or 3')
    return [f'{kind}_{m}' for m in range(1, moment + 1) for kind in ('played', 'actions', 'success')]


def evaluate(df: pd.DataFrame, moment: int) -> dict:
    columns = features(moment)
    required = set(columns + ['player_id', 'join_day', 'future_proxy'])
    if not required.issubset(df.columns) or df.player_id.duplicated().any():
        raise ValueError('Missing columns or duplicate players')
    # Landmark: player must reach the selected scoring moment.
    eligible = df[df[f'played_{moment}'] == 1].copy()
    train = eligible[(eligible.join_day < 60) & eligible.future_proxy.notna()]
    val = eligible[(eligible.join_day >= 60) & (eligible.join_day < 90) & eligible.future_proxy.notna()]
    test_all = eligible[eligible.join_day >= 90]
    test = test_all[test_all.future_proxy.notna()]
    if min(len(train), len(val), len(test)) < 10:
        raise ValueError('Insufficient mature observations in one or more cohorts')
    # Hyperparameter chosen on validation; test is untouched until evaluation.
    candidates = []
    for alpha in (0.1, 1.0, 10.0, 100.0):
        model = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(), Ridge(alpha=alpha))
        model.fit(train[columns], train.future_proxy)
        candidates.append((mean_absolute_error(val.future_proxy, model.predict(val[columns])), alpha, model))
    _, alpha, model = min(candidates, key=lambda item: item[0])
    baseline = DummyRegressor(strategy='mean').fit(train[columns], train.future_proxy)
    output = {'moment': moment, 'n_train': len(train), 'n_validation': len(val), 'n_test_scored': len(test),
              'n_test_eligible': len(test_all), 'outcome_observation_rate': round(len(test)/len(test_all), 4),
              'selected_alpha': alpha}
    for name, estimator in [('baseline', baseline), ('ridge', model)]:
        pred = estimator.predict(test[columns]); y = test.future_proxy.to_numpy()
        output[name] = {'mae': round(float(mean_absolute_error(y,pred)),4), 'rmse': round(float(np.sqrt(mean_squared_error(y,pred))),4),
                        'mean_prediction': round(float(np.mean(pred)),4), 'mean_outcome': round(float(np.mean(y)),4)}
    pred=model.predict(test[columns]); group=pd.qcut(test.future_proxy, 3, labels=['low','middle','high'])
    output['error_by_observed_outcome_tercile'] = {str(label): round(float(np.mean(np.abs(test.future_proxy.to_numpy()[group == label]-pred[group == label]))),4) for label in group.unique()}
    # Artificial missingness sensitivity on test only, without retraining.
    missing = test[columns].copy()
    for col in columns:
        if col.startswith('actions_'): missing[col] = np.nan
    output['mae_when_action_events_missing'] = round(float(mean_absolute_error(test.future_proxy, model.predict(missing))),4)
    return output


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument('--seed',type=int,default=17); parser.add_argument('--players',type=int,default=6000); parser.add_argument('--output',default='results/metrics.json'); args=parser.parse_args()
    data=simulate(args.players,args.seed)
    result={'seed':args.seed,'population':args.players,'experiments':[evaluate(data, 1),evaluate(data, 3)]}
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__ == '__main__': main()
