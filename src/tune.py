"""Stage 1: hyperparameter tuning with a larger budget (40 trials GB, 30 RF), for D1, D3 and a shared D2 configuration."""
import sys, json, os, time
import numpy as np, pandas as pd, optuna
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from common import *
import features as _F
# The published hyperparameters (config/) were tuned with the base predictors (production, management, climate);
# the cycle, pinch-pulse and calendar predictors were added afterwards. Set TUNE_ALL=1 to tune with all predictors.
if os.environ.get('TUNE_ALL') != '1':
    FULL = FULL[:len(_F.FULL_FEATURES)]
optuna.logging.set_verbosity(optuna.logging.WARNING)
which = sys.argv[1]   # D1, D3, D2
N_GB, N_RF = 40, 30

def rf_space(t):
    return dict(n_estimators=t.suggest_int('n_estimators', 250, 650, step=100), max_depth=t.suggest_int('max_depth', 5, 16),
                min_samples_leaf=t.suggest_int('min_samples_leaf', 2, 20), min_samples_split=t.suggest_int('min_samples_split', 4, 40),
                max_features=t.suggest_float('max_features', 0.45, 1.0))
def gb_space(t):
    return dict(n_estimators=t.suggest_int('n_estimators', 100, 350, step=50), learning_rate=t.suggest_float('learning_rate', 0.01, 0.08, log=True),
                max_depth=t.suggest_int('max_depth', 2, 4), min_samples_leaf=t.suggest_int('min_samples_leaf', 5, 30),
                min_samples_split=t.suggest_int('min_samples_split', 10, 45), subsample=t.suggest_float('subsample', 0.65, 1.0),
                max_features=t.suggest_float('max_features', 0.55, 1.0), loss=t.suggest_categorical('loss', ['huber', 'squared_error']))

def fold_mae(df, make, delta, cat):
    out = []
    for tw, vw in cv_splits(df):
        tr, va = df[df['target_date'].isin(tw)], df[df['target_date'].isin(vw)]
        p = pipe(make(), cat).fit(tr[cat + FULL], tr['target_delta' if delta else 'target_next'])
        pr = va['prod_t'].to_numpy() + p.predict(va[cat + FULL]) if delta else p.predict(va[cat + FULL])
        out.append(np.abs(va['target_next'].to_numpy() - np.clip(pr, 0, None)).sum());
    return out

def obj_global(df, kind):
    cat = ['codigo', 'area']
    def f(t):
        if kind == 'RF':
            prm = rf_space(t); e = fold_mae(df, lambda: RandomForestRegressor(**prm, n_jobs=-1, random_state=42), False, cat)
        else:
            prm = gb_space(t); e = fold_mae(df, lambda: GradientBoostingRegressor(**prm, random_state=42), True, cat)
        n = sum(len(df[df['target_date'].isin(vw)]) for _, vw in cv_splits(df))
        return float(sum(e) / n)
    return f

def obj_local(kind):
    cults = [c for c in dev['codigo'].unique() if (dev['codigo'] == c).sum() >= 52]
    splits = cv_splits(dev)
    def f(t):
        prm = rf_space(t) if kind == 'RF' else gb_space(t)
        tot, n = 0.0, 0
        for c in cults:
            dc = dev[dev['codigo'] == c]
            for tw, vw in splits:
                tr, va = dc[dc['target_date'].isin(tw)], dc[dc['target_date'].isin(vw)]
                if len(tr) < 20 or len(va) == 0: continue
                est = RandomForestRegressor(**prm, n_jobs=-1, random_state=42) if kind == 'RF' else GradientBoostingRegressor(**prm, random_state=42)
                p = pipe(est, ['area']).fit(tr[['area'] + FULL], tr['target_next' if kind == 'RF' else 'target_delta'])
                pr = p.predict(va[['area'] + FULL]); pr = pr if kind == 'RF' else va['prod_t'].to_numpy() + pr
                tot += np.abs(va['target_next'].to_numpy() - np.clip(pr, 0, None)).sum(); n += len(va)
        return tot / n
    return f

res = {}
t0 = time.time()
for kind, n in [('GB', N_GB), ('RF', N_RF if which != 'D2' else 20)]:
    if which == 'D2' and kind == 'GB': n = 25
    f = obj_local(kind) if which == 'D2' else obj_global(dev_o if which == 'D1' else dev, kind)
    st = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
    st.optimize(f, n_trials=n)
    res[kind] = st.best_params; res[f'{kind}_cv_mae'] = st.best_value; res[f'{kind}_trials'] = n
    print(which, kind, st.best_value, st.best_params, f'{time.time()-t0:.0f}s', flush=True)
json.dump(res, open(os.path.join(OUT, f'hyper_{which}.json'), 'w'), indent=2, default=float)
