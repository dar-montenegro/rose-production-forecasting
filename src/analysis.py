"""Stage 2: all revision analyses with the re-tuned hyperparameters.
Outputs (outputs/): predictions, accuracy tables (MAE, RMSE, WAPE, MASE, DM two-sided, Holm), 2x2 formulation,
development-only ablation, grouped permutation importance, economic scenarios (10/20/30% discount), tau selection, cost-ratio map."""
import json, os, time
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from common import *

def hp(which, kind):
    f = os.path.join(OUT, f'hyper_{which}.json'); f = f if os.path.exists(f) else os.path.join(CONFIG, f'hyper_{which}.json')
    h = json.load(open(f))[kind]
    for k in ['n_estimators', 'max_depth', 'min_samples_leaf', 'min_samples_split']:
        if k in h: h[k] = int(h[k])
    return h
H = {w: {k: hp(w, k) for k in ['RF', 'GB']} for w in ['D1', 'D2', 'D3']}
CAT = ['codigo', 'area']
t0 = time.time(); log = lambda m: print(f'[{time.time()-t0:6.0f}s] {m}', flush=True)

def make(kind, prm, seed, target='native'):
    if kind == 'RF': return RandomForestRegressor(**prm, n_jobs=-1, random_state=seed)
    return GradientBoostingRegressor(**prm, random_state=seed)

def fit_predict(train, tst, kind, prm, seed, cat, form):
    """form: 'level' (target Y_{t+1}) or 'delta' (target Y_{t+1}-Y_t)."""
    p = pipe(make(kind, prm, seed), cat).fit(train[cat + FULL], train['target_next' if form == 'level' else 'target_delta'])
    pr = p.predict(tst[cat + FULL])
    return np.clip(pr if form == 'level' else tst['prod_t'].to_numpy() + pr, 0, None)

P = test[['codigo', 'area', 'fecha', 'target_date', 'grupo', 'vol_dev', 'mase_scale', 'prod_t', 'target_next']].copy()
P['Persistence'] = P['prod_t']

# ---------- D1, D3 (10 seeds), D2 (5 seeds) ----------
for kind, form in [('RF', 'level'), ('GB', 'delta')]:
    s1 = [fit_predict(dev_o, test, kind, H['D1'][kind], s, CAT, form) for s in range(10)]
    s3 = [fit_predict(dev, test, kind, H['D3'][kind], s, CAT, form) for s in range(10)]
    for s in range(10):
        P[f'{kind}_D1_s{s}'] = s1[s]; P[f'{kind}_D3_s{s}'] = s3[s]
    P[f'{kind}_D1'] = np.mean(s1, axis=0); P[f'{kind}_D3'] = np.mean(s3, axis=0)
    loc = np.zeros((5, len(test)))
    for c in test['codigo'].unique():
        tr, idx = dev[dev['codigo'] == c], np.where(test['codigo'] == c)[0]
        for s in range(5):
            loc[s, idx] = test['prod_t'].to_numpy()[idx] if len(tr) < 52 else fit_predict(tr, test.iloc[idx], kind, H['D2'][kind], s, ['area'], form)
    for s in range(5): P[f'{kind}_D2_s{s}'] = loc[s]
    P[f'{kind}_D2'] = loc.mean(axis=0)
    log(f'{kind} designs done')

# ---------- 2x2 formulation (global design, 5 seeds) ----------
for kind in ['RF', 'GB']:
    for form in ['level', 'delta']:
        P[f'{kind}_{form}_2x2'] = np.mean([fit_predict(dev, test, kind, H['D3'][kind], s, CAT, form) for s in range(5)], axis=0)
log('2x2 done')
P.to_csv(os.path.join(OUT, 'predictions_accuracy.csv'), index=False)

# ---------- accuracy metrics ----------
GROUPS = {'original': ['original'], 'new_in_domain': ['new_in_domain'], 'new_low_volume': ['new_low_volume'],
          'new_all': ['new_in_domain', 'new_low_volume'], 'all': ['original', 'new_in_domain', 'new_low_volume']}
def acc_rows(models, tag):
    rows = []
    for g, gl in GROUPS.items():
        Q = P[P['grupo'].isin(gl)]; y = Q['target_next']; eP = (y - Q['Persistence']).abs(); wP = eP.groupby(Q['target_date']).mean()
        maseP = (eP / Q['mase_scale']).mean()
        for m in models:
            e = (y - Q[m]).abs(); wm = e.groupby(Q['target_date']).mean(); dv = (wP - wm).to_numpy()
            st, p2, pg = dm_test(dv); lo, hi = block_ci(dv)
            per = Q.assign(eP=eP, eM=e).groupby('codigo')[['eP', 'eM']].mean()
            r = dict(set=tag, group=g, series=Q.groupby(['codigo', 'area']).ngroups, cultivars=Q['codigo'].nunique(), model=m,
                     MAE=e.mean(), MAE_persistence=eP.mean(), skill_MAE=100 * (1 - e.mean() / eP.mean()),
                     RMSE=np.sqrt(((y - Q[m]) ** 2).mean()), WAPE=100 * e.sum() / y.sum(),
                     MASE=(e / Q['mase_scale']).mean(), MASE_persistence=maseP, DM=st, p_two=p2, p_one=pg, ci_lo=lo, ci_hi=hi,
                     cultivars_better=int((per.eM < per.eP).sum()))
            seeds = [c for c in P.columns if c.startswith(m + '_s')]
            if seeds:
                ss = [100 * (1 - (y - Q[c]).abs().mean() / eP.mean()) for c in seeds]
                r['skill_min'], r['skill_max'] = min(ss), max(ss)
            rows.append(r)
    return rows
acc = pd.DataFrame(acc_rows(['RF_D1', 'GB_D1', 'RF_D2', 'GB_D2', 'RF_D3', 'GB_D3'], 'designs') +
                   acc_rows(['RF_level_2x2', 'RF_delta_2x2', 'GB_level_2x2', 'GB_delta_2x2'], '2x2'))
fam = acc['set'].eq('designs') & acc['group'].isin(['original', 'new_in_domain', 'new_low_volume', 'all'])
acc.loc[fam, 'p_holm'] = holm(acc.loc[fam, 'p_two'])
acc.to_csv(os.path.join(OUT, 'accuracy.csv'), index=False)
log('accuracy done')

# ---------- development-only ablation (rolling-origin validation, D3 GB) ----------
abl = []
for name, feats in [('AR', AR), ('AR + management', AR + MG), ('AR + climate', AR + CL), ('Full', FULL)]:
    num = den = 0.0
    for tw, vw in cv_splits(dev):
        tr, va = dev[dev['target_date'].isin(tw)], dev[dev['target_date'].isin(vw)]
        p = pipe(make('GB', H['D3']['GB'], 0), CAT).fit(tr[CAT + feats], tr['target_delta'])
        pr = np.clip(va['prod_t'].to_numpy() + p.predict(va[CAT + feats]), 0, None)
        num += np.abs(va['target_next'].to_numpy() - pr).sum(); den += len(va)
    abl.append(dict(features=name, n_features=len(feats), cv_MAE=num / den))
pers = sum(np.abs(dev[dev['target_date'].isin(vw)]['target_next'] - dev[dev['target_date'].isin(vw)]['prod_t']).sum() for _, vw in cv_splits(dev)) / \
       sum(len(dev[dev['target_date'].isin(vw)]) for _, vw in cv_splits(dev))
abl = pd.DataFrame(abl); abl['cv_MAE_persistence'] = pers; abl['skill'] = 100 * (1 - abl.cv_MAE / pers)
abl.to_csv(os.path.join(OUT, 'ablation_development.csv'), index=False)
log('ablation done')

# ---------- grouped permutation importance on the last development fold ----------
tw, vw = cv_splits(dev)[-1]
tr, va = dev[dev['target_date'].isin(tw)], dev[dev['target_date'].isin(vw)].copy()
mdl = pipe(make('GB', H['D3']['GB'], 0), CAT).fit(tr[CAT + FULL], tr['target_delta'])
y_va, base_prod = va['target_next'].to_numpy(), va['prod_t'].to_numpy()
def mae_of(df): return np.abs(y_va - np.clip(base_prod + mdl.predict(df[CAT + FULL]), 0, None)).mean()   # reconstruction uses observed Y_t
base = mae_of(va); rng = np.random.default_rng(42); imp = []
groups_feat = {'Production history': AR, 'Management': MG, 'Climate': CL}
for gname, feats in list(groups_feat.items()) + [(f, [f]) for f in FULL]:
    vals = []
    for r in range(20):
        perm = va.copy(); idx = rng.permutation(len(va))
        perm[feats] = va[feats].to_numpy()[idx]          # joint permutation of the group's columns
        vals.append(mae_of(perm) - base)
    imp.append(dict(feature=gname, kind='group' if gname in groups_feat else 'single', increase_MAE=np.mean(vals), sd=np.std(vals)))
imp = pd.DataFrame(imp); imp.to_csv(os.path.join(OUT, 'permutation_importance_dev.csv'), index=False)
log('importance done')

# ---------- economics: scenarios, calibration, quantile GB ----------
grid = np.round(np.arange(0.30, 1.5001, 0.002), 3)
TAUS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60]
devq = dev[dev['prod_t'] > 0].copy(); devq['growth'] = (devq['target_next'] / devq['prod_t'] - 1).clip(-0.95, 3.0)
def fit_q(train, tau, seed):
    prm = dict(H['D3']['GB']); prm.update(loss='quantile', alpha=tau)
    return pipe(GradientBoostingRegressor(**prm, random_state=seed), CAT).fit(train[CAT + FULL], train['growth'])
def pred_q(m, df): return np.clip(df['prod_t'].to_numpy() * (1 + m.predict(df[CAT + FULL])), 0, None)
# out-of-fold predictions on development folds (GB point and quantiles)
oof = []
for f, (tw, vw) in enumerate(cv_splits(dev)):
    trq, tr0, va = devq[devq['target_date'].isin(tw)], dev[dev['target_date'].isin(tw)], dev[dev['target_date'].isin(vw)]
    o = pd.DataFrame({'y': va['target_next'].to_numpy(), 'yt': va['prod_t'].to_numpy(), 'fold': f})
    o['gb'] = fit_predict(tr0, va, 'GB', H['D3']['GB'], 0, CAT, 'delta')
    for tau in TAUS:
        o[f'q{tau}'] = pred_q(fit_q(trq, tau, 0), va)
    oof.append(o); log(f'oof fold {f} done')
oof = pd.concat(oof); oof.to_csv(os.path.join(OUT, 'oof_development.csv'), index=False)

econ, tausel, params = [], [], {}
for sc, dl in SCEN.items():
    L = lambda y, yh: loss_vec(y, yh, dl).sum()
    k_pc = grid[int(np.argmin([L(dev['target_next'], k * dev['prod_t']) for k in grid]))]
    k_pc3 = grid[int(np.argmin([L(dev_o['target_next'], k * dev_o['prod_t']) for k in grid]))]
    k_gb = grid[int(np.argmin([L(oof['y'], k * oof['gb']) for k in grid]))]
    tl = {tau: L(oof['y'], oof[f'q{tau}']) for tau in TAUS}
    tau_star = min(tl, key=tl.get)
    for tau in TAUS:
        tausel.append(dict(scenario=sc, tau=tau, cv_loss=tl[tau], cv_MAE=np.abs(oof['y'] - oof[f'q{tau}']).mean()))
    qs = [pred_q(fit_q(devq, tau_star, s), test) for s in range(3)]
    P[f'QGB_{sc}'] = np.mean(qs, axis=0)
    for s in range(3): P[f'QGB_{sc}_s{s}'] = qs[s]
    P[f'PC_{sc}'] = k_pc * P['prod_t']; P[f'PC3_{sc}'] = k_pc3 * P['prod_t']; P[f'GBcal_{sc}'] = k_gb * P['GB_D3']
    params[sc] = dict(discount=dl, k_PC=float(k_pc), k_PC_3cultivars=float(k_pc3), k_GB=float(k_gb), tau_star=tau_star,
                      tau_theory=tau_theory(dl))
    for g, gl in {'original': ['original'], 'new_in_domain': ['new_in_domain'], 'all': list(set(P['grupo']))}.items():
        Q = P[P['grupo'].isin(gl)]; y = Q['target_next'].to_numpy(); wk = Q['target_date'].to_numpy()
        LP = loss_vec(y, Q['Persistence'], dl); LPC = loss_vec(y, Q[f'PC_{sc}'], dl); LPC3 = loss_vec(y, Q[f'PC3_{sc}'], dl)
        best_ref = f'PC_{sc}' if LPC.sum() <= LPC3.sum() else f'PC3_{sc}'
        Lbest = LPC if best_ref == f'PC_{sc}' else LPC3
        for m in ['Persistence', 'GB_D3', 'RF_D3', f'PC3_{sc}', f'PC_{sc}', f'GBcal_{sc}', f'QGB_{sc}']:
            Lm = loss_vec(y, Q[m], dl)
            dv = (pd.Series(Lbest).groupby(wk).sum() - pd.Series(Lm).groupby(wk).sum()).to_numpy()
            st, p2, pg = dm_test(dv); lo, hi = block_ci(dv)
            r = dict(scenario=sc, discount=dl, group=g, model=m, loss=Lm.sum(), saving_vs_persistence=100 * (1 - Lm.sum() / LP.sum()),
                     saving_vs_PC_global=100 * (1 - Lm.sum() / LPC.sum()), saving_vs_best_PC=100 * (1 - Lm.sum() / Lbest.sum()),
                     best_PC=best_ref, DM_p_two_vs_best_PC=p2, DM_p_one_vs_best_PC=pg, ci_lo=lo, ci_hi=hi, MAE=np.abs(y - Q[m]).mean())
            seeds = [c for c in P.columns if c.startswith(m + '_s')]
            if seeds:
                ss = [100 * (1 - loss_vec(y, Q[c], dl).sum() / Lbest.sum()) for c in seeds]
                r['saving_vs_best_PC_min'], r['saving_vs_best_PC_max'] = min(ss), max(ss)
            econ.append(r)
    log(f'economics {sc} done')
econ = pd.DataFrame(econ)
m = econ['model'].str.startswith(('GBcal', 'QGB')) & econ['group'].eq('all')
econ.loc[m, 'p_holm'] = holm(econ.loc[m, 'DM_p_two_vs_best_PC'])
econ.to_csv(os.path.join(OUT, 'economics.csv'), index=False)
pd.DataFrame(tausel).to_csv(os.path.join(OUT, 'tau_selection.csv'), index=False)
json.dump(params, open(os.path.join(OUT, 'economic_parameters.json'), 'w'), indent=2, default=float)
# degeneracy check of the old loss and of the revised one: committing nothing
for dl in [0.0] + list(SCEN.values()):
    Q = P[P['grupo'] == 'original']; y = Q['target_next'].to_numpy()
    print(f'discount {dl:.2f}: loss persistence {loss_vec(y, Q["Persistence"], dl).sum():,.0f} | zero forecast {loss_vec(y, 0*y, dl).sum():,.0f}')

# cost-ratio map (linear loss), calibrations refitted on development data
rm = []
for r in [0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5]:
    lin = lambda yy, yh: (r * np.maximum(np.asarray(yy) - yh, 0) + np.maximum(yh - np.asarray(yy), 0)).sum()
    kp = grid[int(np.argmin([lin(dev['target_next'], k * dev['prod_t'].to_numpy()) for k in grid]))]
    kg = grid[int(np.argmin([lin(oof['y'], k * oof['gb'].to_numpy()) for k in grid]))]
    y = P['target_next']; Lp = lin(y, P['Persistence'].to_numpy())
    rm.append(dict(r=r, k_PC=kp, k_GB=kg, saving_PC=100 * (1 - lin(y, kp * P['prod_t'].to_numpy()) / Lp),
                   saving_GB=100 * (1 - lin(y, P['GB_D3'].to_numpy()) / Lp), saving_GBcal=100 * (1 - lin(y, kg * P['GB_D3'].to_numpy()) / Lp)))
pd.DataFrame(rm).to_csv(os.path.join(OUT, 'cost_ratio_map.csv'), index=False)
P.to_csv(os.path.join(OUT, 'predictions_all.csv'), index=False)
log('all done')
