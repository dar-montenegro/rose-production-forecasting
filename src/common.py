"""Common setup: data split, series groups, model pipeline, economic loss and inference helpers."""
import os, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('ROSE_OUT', os.path.join(os.path.dirname(HERE), 'outputs')); os.makedirs(OUT, exist_ok=True)
CONFIG = os.path.join(os.path.dirname(HERE), 'config')
ORIG = ['Cod-012', 'Cod-013', 'Cod-032']   # the three 'original' cultivars

from features import build_features, FULL_FEATURES as FULL, AR_FEATURES as AR, MANAGEMENT_FEATURES as MG, CLIMATE_FEATURES as CL
from cycle_features import add_cycle_features, CYCLE_FEATURES, PULSE_FEATURES
FULL, MG = list(FULL), list(MG)
ROOT = os.path.dirname(HERE)
DATA_FILE = os.environ.get('ROSE_DATA', os.path.join(ROOT, 'data', 'rose_weekly_anonymized.csv'))
CYCLES_FILE = os.environ.get('ROSE_CYCLES', os.path.join(ROOT, 'data', 'crop_cycles_anonymized.csv'))
TEST_START = pd.Timestamp(os.environ.get('TEST_START', '2025-01-06'))   # 50-week test including the Valentine's Day peak
ALPHA = 0.3        # weight of the pinch pulse, selected on development data
# volume threshold (post hoc): 2,904 stems/week in the raw data = development mean of the smallest original series;
# the anonymized production is multiplied by 1.2537
THR = float(os.environ.get('ROSE_THR', 2904 * 1.2537))
data = build_features(DATA_FILE)
# evaluated series: >= 20 complete weeks among the last 42 target weeks (71 series); test = target weeks from TEST_START
_tw = np.array(sorted(data.loc[data['target_next'].notna(), 'target_date'].unique()))
TEST_WEEKS = list(_tw[-42:]); FIRST_TEST = min(TEST_WEEKS)
_t = data[data['target_date'].isin(TEST_WEEKS) & data['target_next'].notna()].dropna(subset=FULL + ['baseline_ma4'])
_n = _t.groupby(['codigo', 'area']).size()
SERIES = set(_n[_n >= 20].index)
P2c = _t[[(c, a) in SERIES for c, a in zip(_t['codigo'], _t['area'])]][['codigo', 'area', 'fecha', 'target_date']].reset_index(drop=True)
TEST_WEEKS = [w for w in _tw if w >= TEST_START]; FIRST_TEST = min(TEST_WEEKS)
data = add_cycle_features(data, CYCLES_FILE, series=SERIES).sort_values(['codigo', 'area', 'fecha']).reset_index(drop=True)
FULL.extend(CYCLE_FEATURES + PULSE_FEATURES); MG.extend(CYCLE_FEATURES + ['pulse_t', 'pulse_t1', 'pulse_change'])
data['off_level'] = ALPHA * data['pulse_t1'].fillna(0); data['off_delta'] = ALPHA * data['pulse_change'].fillna(0)
_t2 = data[data['target_date'].isin(TEST_WEEKS) & data['target_next'].notna()].dropna(subset=FULL + ['baseline_ma4'])
P2c = _t2[[(c, a) in SERIES for c, a in zip(_t2['codigo'], _t2['area'])]][['codigo', 'area', 'fecha', 'target_date']].reset_index(drop=True)
d = data[[(c, a) in SERIES for c, a in zip(data['codigo'], data['area'])]].copy()
NEED = FULL + ['target_next', 'target_delta', 'baseline_ma4']
dev = d[(d['target_date'] >= pd.Timestamp('2023-01-02')) & (d['target_date'] < FIRST_TEST)].dropna(subset=NEED).copy()
test = P2c[['codigo', 'area', 'fecha']].merge(d, on=['codigo', 'area', 'fecha'], how='left')
assert len(test) == len(P2c)
dev_o = dev[dev['codigo'].isin(ORIG)].copy()
vol = dev.groupby(['codigo', 'area'])['prod_t'].mean().rename('vol_dev')
test = test.join(vol, on=['codigo', 'area'])
test['grupo'] = np.where(test['codigo'].isin(ORIG), 'original', np.where(test['vol_dev'] >= THR, 'new_in_domain', 'new_low_volume'))
# MASE scale: in-sample MAE of persistence per series on development data
mase_scale = dev.assign(e=(dev['target_next'] - dev['prod_t']).abs()).groupby(['codigo', 'area'])['e'].mean().rename('mase_scale')
test = test.join(mase_scale, on=['codigo', 'area'])

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
def pipe(est, cat):
    return Pipeline([('prep', ColumnTransformer([('c', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat)], remainder='passthrough')),
                     ('model', est)])

from sklearn.model_selection import TimeSeriesSplit
def cv_splits(df):
    w = np.array(sorted(df['target_date'].unique()))
    return [(w[a], w[b]) for a, b in TimeSeriesSplit(n_splits=3, test_size=16).split(w)]

# ---------- economic loss (revised) ----------
SBU, HOURS = 482.0, 240.0
LOAD = 1 + 0.1115 + 1/12 + 1/12 + 1/12 + 15/360       # employer IESS 11.15%, 13th and 14th salaries, reserve fund, vacations
RHO = 1.0 / (1/200 + 1/625 + 1/750)                    # 126.05 stems per worker-hour
C_L = LOAD * SBU / HOURS / RHO                         # full labour cost per stem
PRICE, C_S, KAPPA = 0.675, 0.30, 0.30
SCEN = {'S10': 0.10, 'S20': 0.20, 'S30': 0.30}       # discount of uncommitted surplus stems (scenarios)

def loss_vec(y, yh, delta, price=PRICE, c_s=C_S, c_l=C_L):
    y = np.asarray(y, float); yh = np.asarray(yh, float)
    U = np.maximum(y - yh, 0); O = np.maximum(yh - y, 0); K = KAPPA * yh
    LU = delta * price * U + c_l * (0.5 * np.minimum(U, K) + 1.0 * np.maximum(U - K, 0))
    LO = (c_s + c_l) * O
    return LU + LO

def tau_theory(delta, price=PRICE, c_s=C_S, c_l=C_L):
    co = c_s + c_l
    lo = delta * price + 0.5 * c_l; hi = delta * price + 1.0 * c_l
    return lo / (lo + co), hi / (hi + co)

from scipy import stats
def dm_test(dv):
    """Diebold-Mariano with Newey-West variance and Harvey et al. correction (h=1). Returns stat, p_two, p_greater."""
    dv = np.asarray(dv, float); T = len(dv); lag = int(np.floor(4 * (T / 100) ** (2 / 9)))
    dc = dv - dv.mean(); v = dc @ dc / T
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / T
    s = dv.mean() / np.sqrt(v / T) * np.sqrt((T - 1) / T)
    p_g = 1 - stats.t.cdf(s, T - 1)
    return s, 2 * min(p_g, 1 - p_g), p_g

def block_ci(dv, L=4, B=5000, seed=42):
    dv = np.asarray(dv, float); T = len(dv); rng = np.random.default_rng(seed)
    st = rng.integers(0, T - L + 1, size=(B, int(np.ceil(T / L))))
    idx = (st[:, :, None] + np.arange(L)).reshape(B, -1)[:, :T]
    return np.quantile(dv[idx].mean(axis=1), [0.025, 0.975])

def holm(pvals):
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj
