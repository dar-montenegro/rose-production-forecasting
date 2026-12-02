"""Crop-cycle and pinching predictors (article version with the Valentine's Day test; repository v2.0).

A pinch recorded in week p is harvested about one crop cycle (C weeks) later, spread 5/15/60/15/5 % over the target
week -2 ... +2, with 10 % losses (farm estimates). All predictors below are known at the forecast origin t.
"""
import numpy as np
import pandas as pd

SERIES_KEYS = ['codigo', 'area']
SPREAD = {-2: .05, -1: .15, 0: .60, 1: .15, 2: .05}
LOSS = 0.10
CYCLE_FEATURES = ['pinch_exp_t', 'pinch_exp_t1', 'pinch_exp_t2', 'pinch_exp_change', 'prod_cycle_lag', 'cycle_weeks']
PULSE_FEATURES = ['pulse_t', 'pulse_t1', 'pulse_change', 'r_cal', 'weeks_to_valentine']


def _expected(p, w, c):
    """Production expected in week index w from pinches recorded c-2 ... c+2 weeks earlier (NaN if history is too short)."""
    if w - c - 2 < 0:
        return np.nan
    return (1 - LOSS) * sum(wt * p[w - c - j] for j, wt in SPREAD.items() if w - c - j < len(p))


def add_cycle_features(data, cycles_path, series=None, pulse_offset=-1):
    """Adds pinch-expected production with the nominal cycle (weeks t, t+1, t+2 and change), production one cycle
    before the target week, the cycle length, the pinch pulse (cycle shifted by `pulse_offset` weeks; weeks t, t+1 and
    change), the calendar growth of previous years (farm total of `series`) and weeks to Valentine's Day."""
    cy = pd.read_csv(cycles_path)
    cy['area'] = cy['area'].astype(str)
    cyc_c = cy.groupby('codigo')['cycle_days'].mean()
    cyc_all = cy['cycle_days'].median()
    D = data.sort_values(SERIES_KEYS + ['fecha']).merge(cy, on=SERIES_KEYS, how='left')
    D['cycle_days'] = D['cycle_days'].fillna(D['codigo'].map(cyc_c)).fillna(cyc_all)
    D['cycle_weeks'] = np.round(D['cycle_days'] / 7).astype(int)
    cols = {c: np.full(len(D), np.nan) for c in ['pinch_exp_t', 'pinch_exp_t1', 'pinch_exp_t2', 'prod_cycle_lag', 'pulse_t', 'pulse_t1']}
    for _, idx in D.groupby(SERIES_KEYS).indices.items():
        q = D.iloc[idx]
        p = q['pinch'].to_numpy(float); n = len(p)
        c = int(q['cycle_weeks'].iloc[0]); cp = c + pulse_offset
        cols['pinch_exp_t'][idx] = [_expected(p, w, c) for w in range(n)]
        cols['pinch_exp_t1'][idx] = [_expected(p, w + 1, c) for w in range(n)]
        cols['pinch_exp_t2'][idx] = [_expected(p, w + 2, c) for w in range(n)]
        cols['pulse_t'][idx] = [_expected(p, w, cp) for w in range(n)]
        cols['pulse_t1'][idx] = [_expected(p, w + 1, cp) for w in range(n)]
        cols['prod_cycle_lag'][idx] = q['p_bruta'].shift(c - 1).to_numpy()          # Y_{t+1-C}
    for k, v in cols.items():
        D[k] = v
    D['pinch_exp_change'] = D['pinch_exp_t1'] - D['pinch_exp_t']
    D['pulse_change'] = D['pulse_t1'] - D['pulse_t']
    # calendar growth: mean growth from ISO week w to w+1 in previous years
    S = D if series is None else D[[(a, b) in series for a, b in zip(D['codigo'], D['area'])]]
    iso = S['fecha'].dt.isocalendar()
    tot = S.assign(yr=iso['year'].astype(int), iw=iso['week'].astype(int)).groupby(['yr', 'iw'])['p_bruta'].sum().unstack(0)
    gr = tot.shift(-1) / tot
    def ratio(y, w):
        prev = [c for c in gr.columns if c < y]
        if not prev or w not in gr.index:
            return 1.0
        v = gr.loc[w, prev].to_numpy(float)
        m = np.nanmean(v) if np.isfinite(v).any() else np.nan
        return m if np.isfinite(m) else 1.0
    iso = D['fecha'].dt.isocalendar()
    D['r_cal'] = [ratio(y, w) for y, w in zip(iso['year'].astype(int), iso['week'].astype(int))]
    td = D['target_date']
    vy = td.dt.year.where(td.dt.month <= 6, td.dt.year + 1)
    D['weeks_to_valentine'] = (pd.to_datetime(vy.astype(str) + '-02-14') - td).dt.days / 7
    return D.drop(columns=['cycle_days'])
