import os, json, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from common import *
_f = f'{OUT}/hyper_D1.json'; H = json.load(open(_f if os.path.exists(_f) else f'{CONFIG}/hyper_D1.json'))
for k in ['RF', 'GB']:
    for p in ['n_estimators', 'max_depth', 'min_samples_leaf', 'min_samples_split']: H[k][p] = int(H[k][p])
CAT = ['codigo', 'area']
P = pd.read_csv(f'{OUT}/predictions_accuracy.csv', parse_dates=['target_date'])
def fp(kind, form, s):
    est = RandomForestRegressor(**H[kind], n_jobs=-1, random_state=s) if kind == 'RF' else GradientBoostingRegressor(**H[kind], random_state=s)
    m = pipe(est, CAT).fit(dev_o[CAT + FULL], dev_o['target_next' if form == 'level' else 'target_delta'])
    pr = m.predict(test[CAT + FULL]); return np.clip(pr if form == 'level' else test['prod_t'].to_numpy() + pr, 0, None)
rows = []
for kind in ['RF', 'GB']:
    for form in ['level', 'delta']:
        P[f'{kind}_{form}_D1'] = np.mean([fp(kind, form, s) for s in range(5)], axis=0)
for g, gl in {'original': ['original'], 'new_in_domain': ['new_in_domain'], 'new_low_volume': ['new_low_volume'], 'all': list(P.grupo.unique())}.items():
    Q = P[P.grupo.isin(gl)]; eP = (Q.target_next - Q.Persistence).abs().mean()
    rows.append({'group': g, **{f'{k}_{f}': 100 * (1 - (Q.target_next - Q[f'{k}_{f}_D1']).abs().mean() / eP) for k in ['RF', 'GB'] for f in ['level', 'delta']}})
r = pd.DataFrame(rows); r.to_csv(f'{OUT}/d1_2x2.csv', index=False); print(r.round(2).to_string(index=False))
