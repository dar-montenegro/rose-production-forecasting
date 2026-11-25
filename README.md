# Weekly cut-rose production forecasting: global and cost-aware machine learning

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24519245.svg)](https://doi.org/10.5281/zenodo.24519245)

Code and anonymized data for the article *From Accuracy to Decision Value: Global and Cost-Aware Machine Learning
for Weekly Cut-Rose Production Forecasting* (submitted to *Agriculture*, MDPI).

## Data

`data/rose_weekly_anonymized.csv` contains weekly records (2022–2025) of 53 cultivar codes and 82 cultivar–area series
without missing weeks from a commercial greenhouse rose farm in Cayambe, Ecuador.

Anonymization:

* cultivar names were sorted alphabetically and replaced by codes `Cod-001` … `Cod-054` (the three
  "original" cultivars are `Cod-012`, `Cod-013` and `Cod-032`);
* greenhouse areas are labelled `A18` … `A22`;
* production variables (`p_bruta`, `nacional`, `p_exportable`) were multiplied by 1.2537 and the number of plants
  (`n_plantas`) by 1.4675. Relative results (MAE skill, MASE, loss reductions, statistical tests, quantile levels,
  calibration factors) are therefore unchanged, but absolute values (stems, MAE, USD losses) differ from those in the
  article by that factor.

The raw production and management records are commercially confidential and are not distributed.

| Column | Description |
|---|---|
| `codigo`, `area` | cultivar code and greenhouse area |
| `año`, `semana` | year and week (week 53 of 2022 was averaged with week 52) |
| `p_bruta` | gross weekly production (= `p_exportable` + `nacional`; the two components are never used as predictors) |
| `n_plantas`, `densidad`, `edad_registro`, `edad_cierre` | planting plan: plants, plants m⁻², crop age (months) |
| `pinch`, `m3` | weekly pinches and farm-level irrigation volume |
| `est_*` | weather station (weekly means, minima, maxima or sums of causally imputed hourly data) |
| `sen_*` | greenhouse sensor (same aggregation) |

## Code (`src/`)

| Script | Purpose |
|---|---|
| `features.py` | builds the one-week-ahead target and all predictors (only information available at the forecast origin) |
| `common.py` | chronological split (last 42 target weeks = test), series groups, pipelines, economic loss, Diebold–Mariano, block bootstrap, Holm |
| `tune.py D1 \| D2 \| D3` | Optuna TPE tuning with rolling-origin validation (optional: the selected values are in `config/`) |
| `analysis.py` | training designs D1/D2/D3 with several seeds, 2×2 algorithm × target, accuracy and tests, ablation, permutation importance, cost scenarios (10/20/30 % discount), calibrated and quantile GB, cost-ratio map |
| `d1_2x2.py` | 2×2 algorithm × target for the three-cultivar design |
| `descriptives.py` | descriptive statistics of the series |
| `figures.py` | figures of the article |

Results are written to `outputs/` and figures to `figures/`.

## How to run

```bash
pip install -r requirements.txt
cd src
python analysis.py          # about 30-60 min on a laptop
python d1_2x2.py
python descriptives.py
python figures.py
# optional re-tuning (several hours): python tune.py D1; python tune.py D2; python tune.py D3
```

In Google Colab, open `notebooks/run_all.ipynb`.

Environment variables: `ROSE_DATA` (path of the input CSV) and `ROSE_OUT` (output folder).

Because the anonymized values are rounded and tree ensembles are sensitive to small numerical differences, results
obtained from this dataset agree with the article to within about one percentage point of MAE skill (for example, 7.8%
instead of 7.6% for the global GB) and lead to the same conclusions, although p-values near 0.05 can fall on either side of that level (the Holm-adjusted
p-values of the calibrated global GB against calibrated persistence were 0.04 in the article and 0.07-0.08 here); small differences can also arise across library
versions and platforms.
The article used Python 3.13, scikit-learn 1.9.1, pandas 3.0.5, NumPy 2.5.3, SciPy 1.18.1 and Optuna 5.1.0.

## Licence

Code: MIT. Data: CC BY 4.0. Please cite the article when using this material.
