# Weekly cut-rose production forecasting: global, crop-cycle-aware and cost-aware machine learning

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24519245.svg)](https://doi.org/10.5281/zenodo.24519245)

Code and anonymized data for the article *From Accuracy to Decision Value: Global and Cost-Aware Machine Learning
for Weekly Cut-Rose Production Forecasting* (submitted to *Agriculture*, MDPI).

**Version 2.0** reproduces the submitted article: 50-week test (6 January – 15 December 2025) including the
Valentine's Day peak, monthly re-training, crop-cycle and pinching predictors, and a structural formulation in which
the models learn production net of the expected harvest pulse from pinching. Version 1.0 (42-week test, no crop
cycles) remains available in the release history.

## Data

`data/rose_weekly_anonymized.csv`: weekly records (2022–2025) of 53 cultivar codes and 82 cultivar–area series
without missing weeks from a commercial greenhouse rose farm in Cayambe, Ecuador.

`data/crop_cycles_anonymized.csv`: average shoot cycle (pinching to harvest, days) by cultivar and area (78 rows).

Anonymization:

* cultivar names were sorted alphabetically and replaced by codes `Cod-001` … `Cod-054` (the three reference
  cultivars used to train the three-cultivar design are `Cod-012`, `Cod-013` and `Cod-032`);
* greenhouse areas are labelled `A18` … `A22`;
* production variables (`p_bruta`, `nacional`, `p_exportable`) and weekly pinches (`pinch`) were multiplied by 1.2537,
  and the number of plants (`n_plantas`) by 1.4675. Relative results (MAE skill, MASE, loss reductions, statistical
  tests, quantile levels, calibration factors) are therefore unchanged, but absolute values (stems, MAE, USD losses)
  differ from those in the article by that factor.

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
| `cycle_days` (cycles file) | average shoot cycle from pinching to harvest |

## Method in brief

* Pinch-expected production: a pinch recorded in week *p* is harvested about one cycle *C* later, spread 5/15/60/15/5 %
  over the target week −2 … +2, with 10 % losses (farm estimates).
* Pinch pulse: the same with the cycle shortened by one week (timing selected on the 2023–2024 Valentine seasons);
  weight α = 0.3 selected on development data.
* Structural formulation: Random Forest learns `Y(t+1) − α·pulse(t+1)`; Gradient Boosting learns
  `ΔY(t+1) − α·Δpulse(t+1)`; the pulse is added back to the forecast.
* Training designs: three reference cultivars (D1), one model per cultivar (D2), one global model (D3); re-trained
  at the first target week of each month.

## Code (`src/`)

| Script | Purpose |
|---|---|
| `features.py` | target and base predictors (production history, management, climate) |
| `cycle_features.py` | pinch-expected production, production one cycle before, pinch pulse, calendar growth, weeks to Valentine |
| `common.py` | split (development targets before 6 Jan 2025; 50-week test), series groups, pipelines, economic loss, Diebold–Mariano, block bootstrap, Holm |
| `rolling.py` | main analysis: monthly re-training of D1/D2/D3 (RF and GB), 2×2 algorithm × target, accuracy by group and period (Valentine window), economic scenarios, calibrated and quantile GB, cost-ratio map, ablation, permutation importance |
| `tune.py D1 \| D2 \| D3` | Optuna TPE tuning with rolling-origin validation (optional: the selected values are in `config/`) |
| `descriptives.py` | descriptive statistics of the series |
| `figures.py` | figures of the article |

Results are written to `outputs/` and figures to `figures/`. These files are produced from the anonymized dataset, so
absolute values are 1.2537 times those of the article and minor predictors can change order in the importance
ranking. The figures exactly as published, computed from the original data, are in `figures_article/`, numbered as in
the article.

## How to run

```bash
pip install -r requirements.txt
cd src
python rolling.py           # about 1.5-2 h on a laptop
python descriptives.py
python figures.py
# optional re-tuning (several hours): python tune.py D1; python tune.py D2; python tune.py D3
```

In Google Colab, open `notebooks/run_all.ipynb`.

Environment variables: `ROSE_DATA`, `ROSE_CYCLES` (input files), `ROSE_OUT` (output folder), `TEST_START`
(first test week, default 2025-01-06).

The hyperparameters in `config/` were tuned with the production, management and climate predictors; the cycle,
pinch-pulse and calendar predictors were added afterwards (`tune.py` reproduces this by default; set `TUNE_ALL=1`
to tune with all predictors).

Because the anonymized values are rounded and tree ensembles are sensitive to small numerical differences, results
from this dataset can differ slightly from the article (typically within about one percentage point of MAE skill),
and p-values near 0.05 can fall on either side of that level. The article used Python 3.13, scikit-learn 1.9.1,
pandas 3.0.5, NumPy 2.5.3, SciPy 1.18.1 and Optuna 5.1.0.

## Licence

Code: MIT. Data: CC BY 4.0. Please cite the article and this repository (see `CITATION.cff`).
