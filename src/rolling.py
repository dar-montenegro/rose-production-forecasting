"""Main analysis of the article: 50-week test (6 Jan - 15 Dec 2025) including the Valentine's Day peak, monthly
re-training (rolling origin), structural formulation with the pinch pulse (models learn production net of
ALPHA * pulse, which is added back), accuracy, Valentine window, 2x2 algorithm x target, economic scenarios,
cost-aware forecasts, cost-ratio map, development-only ablation and permutation importance.
Hyperparameters, calibration factors, quantile levels, pulse timing and ALPHA are selected on development data
(targets before 6 Jan 2025). Results are written to outputs/."""
import json, os, time
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from common import *
t0 = time.time(); log = lambda m: print(f'[{time.time()-t0:6.0f}s] {m}', flush=True)
N13, N2, N22 = int(os.environ.get('SEEDS13', 5)), int(os.environ.get('SEEDS2', 3)), int(os.environ.get('SEEDS22', 3))

def hp(which, kind):
    f = os.path.join(OUT, f'hyper_{which}.json'); f = f if os.path.exists(f) else os.path.join(CONFIG, f'hyper_{which}.json')
    h = json.load(open(f))[kind]
    for k in ['n_estimators', 'max_depth', 'min_samples_leaf', 'min_samples_split']:
        if k in h: h[k] = int(h[k])
    return h
H = {w: {k: hp(w, k) for k in ['RF', 'GB']} for w in ['D1', 'D2', 'D3']}
CAT = ['codigo', 'area']

def make(kind, prm, seed):
    return RandomForestRegressor(**prm, n_jobs=-1, random_state=seed) if kind == 'RF' else GradientBoostingRegressor(**prm, random_state=seed)
def fit_predict(train, tst, kind, prm, seed, cat, form):
    # structural version: the model learns production net of the pinch pulse; the pulse alpha*Emix(t+1) is added back
    off = 'off_level' if form == 'level' else 'off_delta'
    y = (train['target_next'] if form == 'level' else train['target_delta']) - train[off]
    p = pipe(make(kind, prm, seed), cat).fit(train[cat + FULL], y)
    pr = p.predict(tst[cat + FULL]) + tst[off].to_numpy()
    return np.clip(pr if form == 'level' else tst['prod_t'].to_numpy() + pr, 0, None)

# all rows with an observed target (development + test period); training at refit R uses target_date < R
pool = d[d['target_date'] >= pd.Timestamp('2023-01-02')].dropna(subset=NEED).copy()
tw = np.array(sorted(test['target_date'].unique()))
months = pd.Series(tw).groupby(pd.Series(tw).dt.to_period('M')).min().tolist()      # first test week of each month
REFITS = [(months[i], months[i + 1] if i + 1 < len(months) else tw.max() + np.timedelta64(7, 'D')) for i in range(len(months))]
log(f'{len(REFITS)} refits: ' + ', '.join(str(pd.Timestamp(a).date()) for a, _ in REFITS))

P = test[['codigo', 'area', 'fecha', 'target_date', 'grupo', 'vol_dev', 'mase_scale', 'prod_t', 'target_next']].copy()
P['Persistence'] = P['prod_t']
cols = {}
def put(name, idx, val):
    cols.setdefault(name, np.full(len(P), np.nan))[idx] = val

devq_all = pool[pool['prod_t'] > 0].copy(); devq_all['growth'] = (devq_all['target_next'] / devq_all['prod_t'] - 1).clip(-0.95, 3.0)
def fit_q(train, tau, seed):
    prm = dict(H['D3']['GB']); prm.update(loss='quantile', alpha=tau)
    return pipe(GradientBoostingRegressor(**prm, random_state=seed), CAT).fit(train[CAT + FULL], train['growth'])
def pred_q(m, df): return np.clip(df['prod_t'].to_numpy() * (1 + m.predict(df[CAT + FULL])), 0, None)

# ---------- selection on development data (once): calibration factors and quantile levels ----------
grid = np.round(np.arange(0.30, 1.5001, 0.002), 3)
TAUS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60]
devq = dev[dev['prod_t'] > 0].copy(); devq['growth'] = (devq['target_next'] / devq['prod_t'] - 1).clip(-0.95, 3.0)
oof = []
for f, (twf, vw) in enumerate(cv_splits(dev)):
    trq, tr0, va = devq[devq['target_date'].isin(twf)], dev[dev['target_date'].isin(twf)], dev[dev['target_date'].isin(vw)]
    o = pd.DataFrame({'y': va['target_next'].to_numpy(), 'yt': va['prod_t'].to_numpy(), 'fold': f})
    o['gb'] = fit_predict(tr0, va, 'GB', H['D3']['GB'], 0, CAT, 'delta')
    for tau in TAUS: o[f'q{tau}'] = pred_q(fit_q(trq, tau, 0), va)
    oof.append(o)
oof = pd.concat(oof); oof.to_csv(os.path.join(OUT, 'oof_development.csv'), index=False)
params, tausel = {}, []
for sc, dl in SCEN.items():
    L = lambda y, yh: loss_vec(y, yh, dl).sum()
    tl = {tau: L(oof['y'], oof[f'q{tau}']) for tau in TAUS}
    for tau in TAUS: tausel.append(dict(scenario=sc, tau=tau, cv_loss=tl[tau], cv_MAE=np.abs(oof['y'] - oof[f'q{tau}']).mean()))
    params[sc] = dict(discount=dl, k_PC=float(grid[int(np.argmin([L(dev['target_next'], k * dev['prod_t']) for k in grid]))]),
                      k_PC_3cultivars=float(grid[int(np.argmin([L(dev_o['target_next'], k * dev_o['prod_t']) for k in grid]))]),
                      k_GB=float(grid[int(np.argmin([L(oof['y'], k * oof['gb']) for k in grid]))]),
                      k_RF=None, tau_star=min(tl, key=tl.get), tau_theory=tau_theory(dl))
pd.DataFrame(tausel).to_csv(os.path.join(OUT, 'tau_selection.csv'), index=False)
log('development selection done: ' + json.dumps({k: (v['k_PC_3cultivars'], v['k_GB'], v['tau_star']) for k, v in params.items()}))

# ---------- rolling refits ----------
for R, Rn in REFITS:
    tr = pool[pool['target_date'] < R]; tr_o = tr[tr['codigo'].isin(ORIG)]; trq = devq_all[devq_all['target_date'] < R]
    idx = np.where((P['target_date'] >= R) & (P['target_date'] < Rn))[0]; te = test.iloc[idx]
    for kind, form in [('RF', 'level'), ('GB', 'delta')]:
        for s in range(N13):
            put(f'{kind}_D1_s{s}', idx, fit_predict(tr_o, te, kind, H['D1'][kind], s, CAT, form))
            put(f'{kind}_D3_s{s}', idx, fit_predict(tr, te, kind, H['D3'][kind], s, CAT, form))
        for c in te['codigo'].unique():
            trc = tr[tr['codigo'] == c]; jj = idx[(te['codigo'] == c).to_numpy()]
            for s in range(N2):
                put(f'{kind}_D2_s{s}', jj, test.iloc[jj]['prod_t'].to_numpy() if len(trc) < 52 else
                    fit_predict(trc, test.iloc[jj], kind, H['D2'][kind], s, ['area'], form))
    # factorial: the two combinations not already fitted, for the global and the three-cultivar designs
    for kind, form in [('RF', 'delta'), ('GB', 'level')]:
        for s in range(N22):
            put(f'{kind}_{form}_2x2_s{s}', idx, fit_predict(tr, te, kind, H['D3'][kind], s, CAT, form))
            put(f'{kind}_{form}_D1_s{s}', idx, fit_predict(tr_o, te, kind, H['D1'][kind], s, CAT, form))
    for sc in SCEN:
        for s in range(3): put(f'QGB_{sc}_s{s}', idx, pred_q(fit_q(trq, params[sc]['tau_star'], s), te))
    log(f'refit {pd.Timestamp(R).date()} done ({len(idx)} rows)')

for k, v in cols.items(): P[k] = v
for m in ['RF_D1', 'GB_D1', 'RF_D3', 'GB_D3', 'RF_D2', 'GB_D2', 'RF_delta_2x2', 'GB_level_2x2', 'RF_delta_D1', 'GB_level_D1'] + [f'QGB_{sc}' for sc in SCEN]:
    P[m] = P[[c for c in P.columns if c.startswith(m + '_s')]].mean(axis=1)
P['RF_level_2x2'], P['GB_delta_2x2'] = P['RF_D3'], P['GB_D3']
P['RF_level_D1'], P['GB_delta_D1'] = P['RF_D1'], P['GB_D1']
for sc in SCEN:
    P[f'PC_{sc}'] = params[sc]['k_PC'] * P['prod_t']; P[f'PC3_{sc}'] = params[sc]['k_PC_3cultivars'] * P['prod_t']
    P[f'GBcal_{sc}'] = params[sc]['k_GB'] * P['GB_D3']
P['PC_MAE'] = grid[int(np.argmin([np.abs(dev_o['target_next'] - k * dev_o['prod_t']).sum() for k in grid]))] * P['prod_t']
P['MA4'] = P[['codigo', 'area', 'fecha']].merge(d[['codigo', 'area', 'fecha', 'baseline_ma4', 'baseline_seasonal52']], how='left')['baseline_ma4'].to_numpy()
P['Seasonal52'] = P[['codigo', 'area', 'fecha']].merge(d[['codigo', 'area', 'fecha', 'baseline_seasonal52']], how='left')['baseline_seasonal52'].to_numpy()
P.to_csv(os.path.join(OUT, 'predictions_all.csv'), index=False)
log('predictions saved')

# ---------- accuracy (MAE, RMSE, WAPE, MASE, MAPE excl. zero targets, MdAPE) by group and by period ----------
GROUPS = {'original': ['original'], 'new_in_domain': ['new_in_domain'], 'new_low_volume': ['new_low_volume'],
          'new_all': ['new_in_domain', 'new_low_volume'], 'all': ['original', 'new_in_domain', 'new_low_volume']}
VAL = (P['target_date'] >= pd.Timestamp('2025-01-06')) & (P['target_date'] <= pd.Timestamp('2025-02-03'))
PERIODS = {'full': P['target_date'].notna(), 'valentine': VAL, 'rest': ~VAL}
def acc_rows(models, tag):
    rows = []
    for per, pm in PERIODS.items():
        for g, gl in GROUPS.items():
            Q = P[pm & P['grupo'].isin(gl)]; y = Q['target_next']; eP = (y - Q['Persistence']).abs(); wP = eP.groupby(Q['target_date']).mean()
            nz = y > 0
            for m in models:
                e = (y - Q[m]).abs(); wm = e.groupby(Q['target_date']).mean(); dv = (wP - wm).to_numpy()
                st, p2, pg = dm_test(dv) if len(dv) > 3 else (np.nan,) * 3
                lo, hi = block_ci(dv) if len(dv) > 8 else (np.nan, np.nan)
                pc = Q.assign(eP=eP, eM=e).groupby('codigo')[['eP', 'eM']].mean()
                ape = (e[nz] / y[nz])
                r = dict(set=tag, period=per, group=g, weeks=Q['target_date'].nunique(), series=Q.groupby(['codigo', 'area']).ngroups,
                         cultivars=Q['codigo'].nunique(), model=m, MAE=e.mean(), MAE_persistence=eP.mean(),
                         skill_MAE=100 * (1 - e.mean() / eP.mean()), RMSE=np.sqrt(((y - Q[m]) ** 2).mean()), WAPE=100 * e.sum() / y.sum(),
                         MASE=(e / Q['mase_scale']).mean(), MAPE=100 * ape.mean(), MdAPE=100 * ape.median(), zero_targets=int((~nz).sum()),
                         DM=st, p_two=p2, ci_lo=lo, ci_hi=hi, cultivars_better=int((pc.eM < pc.eP).sum()))
                seeds = [c for c in P.columns if c.startswith(m + '_s')]
                if seeds:
                    ss = [100 * (1 - (y - Q[c]).abs().mean() / eP.mean()) for c in seeds]
                    r['skill_min'], r['skill_max'] = min(ss), max(ss)
                rows.append(r)
    return rows
acc = pd.DataFrame(acc_rows(['Persistence', 'PC_MAE', 'MA4', 'Seasonal52', 'RF_D1', 'GB_D1', 'RF_D2', 'GB_D2', 'RF_D3', 'GB_D3'], 'designs') +
                   acc_rows(['RF_level_2x2', 'RF_delta_2x2', 'GB_level_2x2', 'GB_delta_2x2', 'RF_level_D1', 'RF_delta_D1', 'GB_level_D1', 'GB_delta_D1'], '2x2'))
fam = acc['set'].eq('designs') & acc['group'].eq('all') & acc['period'].eq('full') & acc['model'].str.match(r'(RF|GB)_D')
acc.loc[fam, 'p_holm_all'] = holm(acc.loc[fam, 'p_two'])
acc.to_csv(os.path.join(OUT, 'accuracy.csv'), index=False)
log('accuracy done')

# ---------- economics ----------
econ = []
for sc, dl in SCEN.items():
    for per, pm in PERIODS.items():
        for g, gl in {'original': ['original'], 'new_in_domain': ['new_in_domain'], 'all': list(GROUPS['all'])}.items():
            Q = P[pm & P['grupo'].isin(gl)]; y = Q['target_next'].to_numpy(); wk = Q['target_date'].to_numpy()
            LP = loss_vec(y, Q['Persistence'], dl); LPC = loss_vec(y, Q[f'PC_{sc}'], dl); LPC3 = loss_vec(y, Q[f'PC3_{sc}'], dl)
            best_ref = f'PC_{sc}' if LPC.sum() <= LPC3.sum() else f'PC3_{sc}'; Lbest = LPC if best_ref == f'PC_{sc}' else LPC3
            for m in ['Persistence', 'GB_D3', 'RF_D3', 'GB_D2', f'PC3_{sc}', f'PC_{sc}', f'GBcal_{sc}', f'QGB_{sc}']:
                Lm = loss_vec(y, Q[m], dl)
                dv = (pd.Series(Lbest).groupby(wk).sum() - pd.Series(Lm).groupby(wk).sum()).to_numpy()
                st, p2, pg = dm_test(dv) if len(dv) > 3 else (np.nan,) * 3
                lo, hi = block_ci(dv) if len(dv) > 8 else (np.nan, np.nan)
                r = dict(scenario=sc, discount=dl, period=per, group=g, model=m, loss=Lm.sum(), saving_vs_persistence=100 * (1 - Lm.sum() / LP.sum()),
                         saving_vs_best_PC=100 * (1 - Lm.sum() / Lbest.sum()), best_PC=best_ref, p_two_vs_best_PC=p2, ci_lo=lo, ci_hi=hi)
                seeds = [c for c in P.columns if c.startswith(m + '_s')]
                if seeds:
                    ss = [100 * (1 - loss_vec(y, Q[c], dl).sum() / Lbest.sum()) for c in seeds]
                    r['saving_vs_best_PC_min'], r['saving_vs_best_PC_max'] = min(ss), max(ss)
                econ.append(r)
econ = pd.DataFrame(econ)
m = econ['model'].str.startswith(('GBcal', 'QGB')) & econ['group'].eq('all') & econ['period'].eq('full')
econ.loc[m, 'p_holm'] = holm(econ.loc[m, 'p_two_vs_best_PC'])
econ.to_csv(os.path.join(OUT, 'economics.csv'), index=False)
json.dump(params, open(os.path.join(OUT, 'economic_parameters.json'), 'w'), indent=2, default=float)
log('economics done')

# cost-ratio map (linear loss)
rm = []
for r in [0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5]:
    lin = lambda yy, yh: (r * np.maximum(np.asarray(yy) - yh, 0) + np.maximum(yh - np.asarray(yy), 0)).sum()
    kp = grid[int(np.argmin([lin(dev['target_next'], k * dev['prod_t'].to_numpy()) for k in grid]))]
    kg = grid[int(np.argmin([lin(oof['y'], k * oof['gb'].to_numpy()) for k in grid]))]
    y = P['target_next']; Lp = lin(y, P['Persistence'].to_numpy())
    rm.append(dict(r=r, k_PC=kp, k_GB=kg, saving_PC=100 * (1 - lin(y, kp * P['prod_t'].to_numpy()) / Lp),
                   saving_GB=100 * (1 - lin(y, P['GB_D3'].to_numpy()) / Lp), saving_GBcal=100 * (1 - lin(y, kg * P['GB_D3'].to_numpy()) / Lp)))
pd.DataFrame(rm).to_csv(os.path.join(OUT, 'cost_ratio_map.csv'), index=False)

# ---------- development-only ablation and permutation importance (D3 GB, new hyperparameters) ----------
abl = []
for name, feats in [('AR', AR), ('AR + management', AR + MG), ('AR + climate', AR + CL), ('Full', FULL)]:
    num = den = 0.0
    for twf, vw in cv_splits(dev):
        tr, va = dev[dev['target_date'].isin(twf)], dev[dev['target_date'].isin(vw)]
        p = pipe(make('GB', H['D3']['GB'], 0), CAT).fit(tr[CAT + feats], tr['target_delta'])
        num += np.abs(va['target_next'].to_numpy() - np.clip(va['prod_t'].to_numpy() + p.predict(va[CAT + feats]), 0, None)).sum(); den += len(va)
    abl.append(dict(features=name, n_features=len(feats), cv_MAE=num / den))
pers = sum(np.abs(dev[dev['target_date'].isin(vw)]['target_next'] - dev[dev['target_date'].isin(vw)]['prod_t']).sum() for _, vw in cv_splits(dev)) / \
       sum(len(dev[dev['target_date'].isin(vw)]) for _, vw in cv_splits(dev))
abl = pd.DataFrame(abl); abl['cv_MAE_persistence'] = pers; abl['skill'] = 100 * (1 - abl.cv_MAE / pers)
abl.to_csv(os.path.join(OUT, 'ablation_development.csv'), index=False)
twf, vw = cv_splits(dev)[-1]
tr, va = dev[dev['target_date'].isin(twf)], dev[dev['target_date'].isin(vw)].copy()
mdl = pipe(make('GB', H['D3']['GB'], 0), CAT).fit(tr[CAT + FULL], tr['target_delta'])
y_va, base_prod = va['target_next'].to_numpy(), va['prod_t'].to_numpy()
def mae_of(df): return np.abs(y_va - np.clip(base_prod + mdl.predict(df[CAT + FULL]), 0, None)).mean()
base = mae_of(va); rng = np.random.default_rng(42); imp = []
gf = {'Production history': AR, 'Management': MG, 'Climate': CL}
for gname, feats in list(gf.items()) + [(f, [f]) for f in FULL]:
    vals = []
    for _ in range(20):
        perm = va.copy(); perm[feats] = va[feats].to_numpy()[rng.permutation(len(va))]; vals.append(mae_of(perm) - base)
    imp.append(dict(feature=gname, kind='group' if gname in gf else 'single', increase_MAE=np.mean(vals), sd=np.std(vals)))
pd.DataFrame(imp).to_csv(os.path.join(OUT, 'permutation_importance_dev.csv'), index=False)
log('all done')
