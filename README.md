# PrismBoost

[![PyPI](https://img.shields.io/pypi/v/prismboost.svg)](https://pypi.org/project/prismboost/)
[![Python](https://img.shields.io/pypi/pyversions/prismboost.svg)](https://pypi.org/project/prismboost/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/PrismBoost/PrismBoost/blob/main/LICENSE)

**PrismBoost** is a gradient-boosting classifier/regressor that uses **SEFR oblique splits** at internal nodes (hyperplane splits instead of axis-aligned thresholds), with an optional fast C++ backend.

```python
from prismboost import PrismBoostClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y
)

clf = PrismBoostClassifier(random_state=0)   # capacity parameters adapt to the data
clf.fit(X_train, y_train)
print(clf.score(X_test, y_test))
print(clf.auto_config_)                      # what was chosen for this training set
```

## Adaptive defaults

Every capacity parameter defaults to `"auto"` and is resolved from the training-set shape at `fit` time, the way CatBoost adapts its learning rate to dataset size. The rules were calibrated on the per-dataset Optuna optima of the 121 PMLB benchmark datasets, so an untuned model starts near a sensible configuration instead of one fixed point that under-fits large data and over-fits small data.

| Parameter | `"auto"` rule |
|-----------|---------------|
| `n_estimators` | 200 |
| `learning_rate` | 0.05 below 500 rows, else 0.1 (keeps `learning_rate * n_estimators` near the tuned optimum) |
| `max_depth` | 4 below 500 rows, else 6 |
| `min_samples_leaf` | `sqrt(n_samples) / 2`, clipped to `[5, 30]` |
| `min_samples_split` | `2 * min_samples_leaf` |
| `subsample` | 0.8, or 1.0 below 100 rows |
| `split_mode` | `hybrid` up to 50 features, else `hybrid_sampled` |

Only the shape of `X` is used, never `y`, so folds of equal size resolve identically and no label information leaks. Passing an explicit value disables adaptation for that parameter alone:

```python
clf = PrismBoostClassifier(max_depth=3, random_state=0)  # depth fixed, the rest still auto
clf.fit(X_train, y_train)
clf.max_depth_, clf.n_estimators_   # (3, 200)
```

Class imbalance is deliberately left alone (`class_weight=None`), matching XGBoost and CatBoost defaults. To reproduce pre-0.2 behaviour, pass the old values explicitly: `n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_leaf=10, min_samples_split=2, subsample=1.0, split_mode="hybrid_sampled", feature_screening=None`.

## Leaf regularization (`reg_lambda`)

`reg_lambda` is the L2 penalty on leaf weights, the same knob as XGBoost's `reg_lambda`. It enters
the Newton step as `sum(w r) / (sum(w h) + reg_lambda)` and the split gain as `G^2 / (H + reg_lambda)`.

It defaults to `0.0`, so results from earlier versions are unchanged unless you set it. Raising it
matters most on **imbalanced classification**: a nearly pure leaf has `h = p (1 - p)` close to zero,
so the unregularized Newton step is large and the accumulated scores can saturate the softmax. On a
3-class problem at a 2/10/88 class split, 200 rounds:

| `reg_lambda` | test log loss |
|---|---|
| 0.0 | 0.399 |
| 1.0 | 0.233 |
| 5.0 | 0.207 |
| 20.0 | 0.188 |

(Predicting the class prior scores 0.437 on the same split.) Accuracy-style metrics are much less
sensitive to this than log loss is, which is why the PMLB study above, scored on macro-F1 and
ROC-AUC, did not surface it.

Measured directly: over 33 PMLB datasets with Optuna tuning, `reg_lambda` is neutral on ROC-AUC
(13 wins, 16 losses, median difference 0.0000). It acts on calibrated probabilities, so tune it
when you score with a proper scoring rule such as log loss, or when classes are imbalanced, and
expect little from it on ranking metrics.

## Feature screening (`feature_screening`)

SEFR computes each feature's weight on its own, from that feature's class means, so a feature
that has nothing to do with the residuals still gets a weight. With many such features the
oblique direction is mostly noise. `feature_screening` (default `3.0`) fits each node's SEFR
direction only on the features whose weighted correlation with the node's residuals reaches that
t-statistic, `|corr| sqrt(n_eff - 2) / sqrt(1 - corr^2)`. The strongest feature is always kept,
and the axis-aligned candidates still see every feature. `None` fits SEFR on every feature, as
releases up to 0.5.1 did, and reproduces their results exactly.

Measured with the C++ backend and the default settings, 5-fold CV, `None` against `3.0`:

| Benchmark | `None` | `3.0` | Wins/ties/losses |
|---|---|---|---|
| 75 PMLB classification sets, log loss | 0.809 | 0.651 | 64/0/11 |
| same, accuracy | 0.800 | 0.806 | 38/7/30 |
| 119 regression sets, R^2 | 0.765 | 0.793 | 80/0/39 |
| 62 PMLB Friedman sets, R^2 | 0.834 | 0.880 | 50/0/12 |

On the Friedman sets R^2 no longer falls as irrelevant features are added: at 5, 10, 25, 50 and
100 features it goes 0.888, 0.857, 0.821, 0.768 and 0.512 without screening, and 0.887, 0.877,
0.868, 0.891 and 0.880 with it. Fit time rose 2% to 9%. The largest losses are on small tables
(60 to 150 rows), where a t-test has little power: up to 0.10 R^2, 0.07 accuracy and 0.23 log
loss. Set `feature_screening=None` there, or tune it.

## Early stopping (`eval_set`, `early_stopping_rounds`)

Pass validation data to `fit` and set `early_stopping_rounds` to stop once the validation loss (log
loss for classifiers, squared error for the regressor) has not improved for that many stages. The
ensemble is truncated to the best stage, so `n_estimators` becomes an upper bound:

```python
clf = PrismBoostClassifier(n_estimators=1600, early_stopping_rounds=50)
clf.fit(X_train, y_train, eval_set=(X_val, y_val))
clf.best_iteration_    # stages kept
clf.validation_loss_   # validation loss after each fitted stage
```

Refitting with `n_estimators=clf.best_iteration_` and the same `random_state` reproduces the
early-stopped model exactly. Passing `eval_set` without `early_stopping_rounds` only records
`validation_loss_`. On a 4,000-row binary problem with a 1,600-stage cap, early stopping kept 134
stages, cut fit time from 27 s to 3 s, and lowered test log loss from 0.418 to 0.328.

## Time budget (`fit(time_limit=...)`)

`fit` takes an optional wall-clock budget in seconds. The boosting loop checks the elapsed time
after each stage and stops, keeping the stages fitted so far, so a caller with a deadline gets a
usable model instead of an overrun:

```python
clf = PrismBoostClassifier(n_estimators=4000, split_mode="hybrid", learning_rate=0.02)
clf.fit(X_train, y_train, time_limit=60)        # seconds
```

It composes with early stopping: pass `eval_set` as well and the fit ends at whichever comes
first, keeping the best stage. On a 8,000 x 40 table with a 4,000-stage cap, an unbudgeted fit
took 326 s; the same fit with `time_limit=3` took 3.1 s and kept 38 stages.

Checked between stages, so a single stage on a very large table can still overshoot: this bounds
the loop rather than guaranteeing a hard deadline. `None` (the default) means no budget.

## Threads (`n_jobs`)

Since 0.7.0 the C++ backend fits and predicts on every CPU core. `n_jobs` sets how many threads
it uses: `None` (the default) takes the `PRISMBOOST_NUM_THREADS` environment variable when it is
set and every CPU otherwise, `-1` is every CPU, `-2` all but one, and a positive number is that
many threads.

```python
clf = PrismBoostClassifier(n_jobs=4)
```

The thread count never changes the model. Every sum adds its terms in the same order however many
threads run, so `n_jobs=1` and `n_jobs=-1` grow the same trees, bit for bit. They are also the
trees 0.6.0 grew: 132 fits matched the 0.6.0 wheel exactly on macOS arm64. Small nodes run on one
thread, since starting threads would cost them more than it saves.

Default settings, measured on an Apple M-series machine with 14 threads:

| Table | 0.6.0 | 0.7.0, `n_jobs=1` | 0.7.0, 14 threads |
|---|---|---|---|
| 1,000 x 10 | 0.35 s | 0.29 s | 0.30 s |
| 5,000 x 30 | 7.4 s | 3.2 s | 1.35 s |
| 20,000 x 50 | 69 s | 17.7 s | 4.3 s |
| 100,000 x 50 | 521 s | 92 s | 16 s |
| 503,775 x 89 | 1,488 s | 297 s | 61 s |

The first four tables are synthetic; the last is one cross-validation fold of a Kaggle Playground
dataset. When several fits run at once in separate processes, as with scikit-learn's
`cross_val_score(..., n_jobs=k)` or AutoGluon's bagging, give each fit its share of the cores
(for example `n_jobs=1` with as many processes as cores), or they will compete for the same ones.

## Why oblique boosting?

Axis-aligned GBDTs approximate curved boundaries with staircases. PrismBoost fits **linear (oblique) splits**, so decision surfaces on non-linear problems are typically smoother.

<p align="center">
  <img src="docs/images/moons_surface.jpg" alt="PrismBoost vs XGBoost probability surfaces on moons" width="720"/>
</p>

<p align="center"><em>Predicted-probability surfaces on moons: PrismBoost (left) vs XGBoost (right).</em></p>

<p align="center">
  <img src="docs/images/decision_boundaries_grid.jpg" alt="Decision boundaries on six synthetic 2D datasets" width="720"/>
</p>

<p align="center"><em>Decision boundaries on six synthetic 2D datasets (rows) across classifiers (columns). Lower surface roughness <code>S</code> is smoother.</em></p>

<p align="center">
  <img src="docs/images/smoothness_bar.png" alt="Mean surface roughness by classifier" width="560"/>
</p>

## Benchmark highlights (PMLB)

> [!NOTE]
> These numbers were produced before 0.3.0 and understate PrismBoost. The C++ core was
> compiled with `-ffast-math` at the time, which broke the split search (see the 0.3.0
> release notes); removing it improved ROC-AUC on 22 of 30 re-run datasets, by up to
> 0.02. The table below is the 0.2.0 result and a full re-run is pending.

Evaluated on **121** Penn Machine Learning Benchmark classification datasets against strong baselines (CatBoost, LightGBM, LightGBM-linear, XGBoost, SPORF, Random Forest, Logistic Regression). Hyperparameters are tuned with Optuna; scores are repeated stratified CV.

**Median scores** (higher is better for F1 / ROC-AUC; lower is better for inference latency):

| Model | Median macro-F1 | Median ROC-AUC | Median inference (ms/row) |
|-------|----------------:|---------------:|-------------------------:|
| **PrismBoost** | **0.903** | 0.976 | **0.056** |
| CatBoost | 0.892 | **0.976** | 0.184 |
| XGBoost | 0.875 | 0.970 | 0.615 |
| LightGBM-linear | 0.875 | 0.970 | 0.567 |
| LightGBM | 0.870 | 0.972 | 0.550 |
| Random Forest | 0.862 | 0.964 | 5.140 |
| SPORF | 0.856 | 0.970 | 10.058 |
| Logistic Regression | 0.822 | 0.942 | 0.053 |

**Average ranks** (1 = best; Friedman tests significant for macro-F1 and ROC-AUC):

| Model | Macro-F1 rank | ROC-AUC rank |
|-------|--------------:|-------------:|
| CatBoost | **3.33** | **3.48** |
| **PrismBoost** | **3.88** | 4.26 |
| LightGBM-linear | 3.99 | 4.26 |
| LightGBM | 4.10 | 4.10 |
| XGBoost | 4.31 | 4.24 |
| Logistic Regression | 5.31 | 5.66 |
| Random Forest | 5.48 | 5.31 |
| SPORF | 5.61 | 4.70 |

<p align="center">
  <img src="docs/images/cd_diagram.png" alt="Nemenyi critical-difference diagrams" width="720"/>
</p>

<p align="center"><em>Nemenyi critical-difference diagrams (α = 0.05). Models connected by a bar are not significantly different.</em></p>

On these data, PrismBoost is competitive with modern GBDTs on accuracy while remaining among the **fastest at inference** (second only to logistic regression; fastest non-linear model by median latency).

## Install

```bash
pip install prismboost
```

Requires Python 3.10–3.13. A C++17 compiler and CMake are used when building the optional native extension (included for common platforms via wheels / sdist build).

From source (editable / development):

```bash
pip install -e ".[dev]"
```

If the C++ extension fails to build, the package still works via the pure-Python backend.

Extras:

```bash
pip install "prismboost[examples]"   # Optuna for the tuning example
pip install "prismboost[dev]"        # pytest, ruff
```

## Public API

| Name | Description |
|------|-------------|
| `PrismBoostClassifier` | Classifier (sklearn-compatible) |
| `PrismBoostRegressor` | Regressor |
| `SEFR` | Linear weak learner used inside oblique splits |
| `auto_boosting_config(n_samples, n_features)` | The `"auto"` default rules, callable for inspection |

### Legacy names

The project was previously called SEFRBoost. Those names are aliases of the
classes above — the same objects, so `isinstance` checks and old pickles keep
working — and are kept for backwards compatibility:

| Legacy name | Now |
|------|-------------|
| `SEFRBoostClassifier` / `SEFRBoostRegressor` | `PrismBoostClassifier` / `PrismBoostRegressor` |
| `SEFRGradientBoostingClassifier` / `SEFRGradientBoostingRegressor` | `PrismBoostClassifier` / `PrismBoostRegressor` |
| `prismboost.sefr_gbdt`, `prismboost.sefr_boost` | `prismboost.prism_boost` |

`SEFR` itself is not legacy: it is the linear model that produces each oblique
split, and it keeps its name.

## Features

- Oblique tree splits from SEFR (closed-form linear separator)
- Binary and multiclass classification; regression
- Newton (second-order) split gain and leaf values, as in XGBoost and CatBoost;
  `second_order=False` selects the first-order variant, where the per-sample
  Hessian is replaced by 1 so the gain becomes variance reduction and leaves
  hold the mean residual
- C++ backend for fast fit/predict, on every CPU core, with results that do not depend on the thread count
- sklearn estimator API (`fit`, `predict`, `predict_proba`, pipelines, pickling)
- Works with Optuna / GridSearchCV / RandomizedSearchCV

## Examples

```bash
pip install "prismboost[examples]"
python examples/quickstart.py
python examples/optuna_tuning.py --n-trials 20
```

- [`examples/quickstart.py`](examples/quickstart.py) — minimal fit / score
- [`examples/optuna_tuning.py`](examples/optuna_tuning.py) — Optuna CV search over trees, depth, learning rate, `split_mode`, and scaler

Docs mirror: [`docs/optuna_tuning.rst`](docs/optuna_tuning.rst).

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

## License

This project is licensed under the [MIT License](https://github.com/PrismBoost/PrismBoost/blob/main/LICENSE).

Third-party note: `prismboost._utils` includes code derived from [wnb](https://github.com/msamogh/wnb) under the [BSD 3-Clause License](https://github.com/PrismBoost/PrismBoost/blob/main/src/prismboost/licenses/BSD-3-Clause.txt).

## Citation

If you use PrismBoost in academic work, please cite the accompanying paper (to be updated on publication).

## Authors

- Hamidreza Keshavarz
- Reza Rawassizadeh
