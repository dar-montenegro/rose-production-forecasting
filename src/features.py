"""Feature construction for weekly cut-rose production forecasting.

Builds the cultivar-area panel, the one-week-ahead target and all predictors
using only information available at the forecast origin (end of week t).
Input: the anonymized weekly dataset (data/rose_weekly_anonymized.csv).
"""
import numpy as np
import pandas as pd

GDD_BASE_C = 7.0
SERIES_KEYS = ['codigo', 'area']
CATEGORICAL = ['codigo', 'area']

AR_FEATURES = ['prod_t', 'prod_lag_1', 'prod_lag_2', 'prod_lag_3', 'prod_lag_4', 'prod_lag_8', 'prod_lag_12',
               'prod_mean_4', 'prod_std_4', 'prod_mean_8', 'prod_std_8', 'prod_mean_12', 'prod_std_12',
               'delta_prod_t', 'delta_prod_lag_1', 'delta_prod_lag_2', 'delta_prod_lag_3', 'delta_prod_lag_4']
MANAGEMENT_FEATURES = ['n_plantas', 'edad_registro', 'edad_cierre', 'densidad', 'pinch',
                       'pinch_sum_4', 'pinch_sum_8', 'pinch_sum_16', 'm3']
CLIMATE_FEATURES = ['est_temperatura_promedio', 'est_temperatura_max', 'est_temperatura_min', 'est_humedad_promedio',
                    'est_precipitacion_sum', 'est_rad_solar_promedio', 'est_evapotranspiracion_promedio',
                    'sen_temperatura_promedio', 'sen_temperatura_max', 'sen_temperatura_min', 'sen_humedad_promedio',
                    'gdd_t', 'delta_temp_station_sensor', 'gdd_sum_4', 'gdd_sum_8', 'gdd_sum_16',
                    'rad_mean_4', 'rad_mean_8', 'rad_mean_16', 'temp_mean_4', 'temp_mean_8', 'temp_mean_16',
                    'hum_mean_4', 'hum_mean_8', 'hum_mean_16']
FULL_FEATURES = AR_FEATURES + MANAGEMENT_FEATURES + CLIMATE_FEATURES


def load_panel(path):
    """Read the weekly file, date each week (Monday) and run integrity checks."""
    raw = pd.read_csv(path)
    iso = raw['año'].astype(int).astype(str) + '-W' + raw['semana'].astype(int).astype(str).str.zfill(2) + '-1'
    df = raw.copy()
    df['area'] = df['area'].astype(str)
    df['fecha'] = pd.to_datetime(iso, format='%G-W%V-%u')
    df = df.sort_values(['codigo', 'area', 'fecha']).reset_index(drop=True)
    assert df.duplicated(['codigo', 'area', 'fecha']).sum() == 0, 'duplicate cultivar-area-week keys'
    for _, g in df.groupby(SERIES_KEYS):
        exp = pd.date_range(g['fecha'].min(), g['fecha'].max(), freq='7D')
        assert len(g) == len(exp), 'a series contains missing weeks'
    # gross = exportable + national; both components are excluded from the predictors
    assert np.allclose(df['p_bruta'], df['nacional'] + df['p_exportable'], rtol=1e-6, atol=0.05)
    return df


def build_features(path):
    data = load_panel(path)
    g = data.groupby(SERIES_KEYS)
    data['target_next'] = g['p_bruta'].shift(-1)
    data['target_date'] = data['fecha'] + pd.Timedelta(days=7)
    data['target_delta'] = data['target_next'] - data['p_bruta']
    data['prod_t'] = data['p_bruta']
    for lag in [1, 2, 3, 4, 8, 12]:
        data[f'prod_lag_{lag}'] = g['p_bruta'].shift(lag)
    data['delta_prod_t'] = g['p_bruta'].diff()
    for lag in [1, 2, 3, 4]:
        data[f'delta_prod_lag_{lag}'] = data.groupby(SERIES_KEYS)['delta_prod_t'].shift(lag)
    roll = lambda col, w, f: data.groupby(SERIES_KEYS)[col].transform(lambda s: getattr(s.rolling(w, min_periods=w), f)())
    for w in [4, 8, 12]:
        data[f'prod_mean_{w}'] = roll('p_bruta', w, 'mean'); data[f'prod_std_{w}'] = roll('p_bruta', w, 'std')
    data['baseline_persistence'] = data['p_bruta']
    data['baseline_ma4'] = data['prod_mean_4']
    data['baseline_seasonal52'] = g['p_bruta'].shift(51)       # same week one year before the target week
    for w in [4, 8, 16]:
        data[f'pinch_sum_{w}'] = roll('pinch', w, 'sum')
    data['gdd_t'] = np.maximum(data['sen_temperatura_promedio'] - GDD_BASE_C, 0) * 7.0
    data['delta_temp_station_sensor'] = data['est_temperatura_promedio'] - data['sen_temperatura_promedio']
    for w in [4, 8, 16]:
        data[f'gdd_sum_{w}'] = roll('gdd_t', w, 'sum')
        data[f'rad_mean_{w}'] = roll('est_rad_solar_promedio', w, 'mean')
        data[f'temp_mean_{w}'] = roll('sen_temperatura_promedio', w, 'mean')
        data[f'hum_mean_{w}'] = roll('sen_humedad_promedio', w, 'mean')
    return data
