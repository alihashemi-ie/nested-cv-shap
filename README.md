# nested-cv-shap
Nested cross-validation and SHAP interpretation framework for binary prediction models on tabular data, in Python and R.

# Nested CV + SHAP figures for binary classification

## Purpose and Research Context

This repository provides a flexible Python- and R-based framework for developing, evaluating, and interpreting binary classification and prediction models using structured research and clinical datasets.

The codebase was used to develop and evaluate the machine learning models reported in the following accepted research article:

> **"A machine learning approach for predicting endometrial cancer risk in postmenopausal women using non-invasive clinical and sonographic features: A retrospective study."**
> Journal: *PLOS ONE* | Manuscript ID: PONE-D-26-21406R1 | Publication status: Accepted

The workflow incorporates a range of analytical methods, including repeated stratified nested cross-validation, hyperparameter optimization, probability calibration, decision-threshold selection, bootstrap confidence intervals, model performance evaluation, ROC analysis, calibration assessment, and model interpretability using SHAP (SHapley Additive exPlanations).

Although initially applied to the aforementioned research, the framework is designed to support a broad range of predictive modeling applications across different research domains. Users can adapt the outcome variable, predictor features, model configurations, validation strategies, and evaluation criteria to meet their specific research objectives and dataset characteristics.

The repository also includes tools for generating SHAP summary plots and feature-dependence visualizations, facilitating the interpretation of model predictions and the assessment of individual feature contributions.

**Customization:** Although the workflow is designed as a reusable starting point, certain modeling components and analytical procedures are predefined. Users should review and modify the configuration settings and task-specific sections before applying the scripts to different prediction problems.

**Reproducibility:** The scripts are provided to promote transparency in model development, systematic evaluation, and reproducibility of the reported research findings.

> **Important:** This repository contains research-oriented code and is not intended to function as a standalone clinical decision-support system.

## Overview

Leakage-safe model evaluation and SHAP figures for **tabular binary-outcome data**,
available in **Python** and **R**. The two implementations are independent but share
the same design, config keys, output file names and a common SHAP interchange file,
so you can mix and match (e.g. run the pipeline in Python, draw the figures in R).

```
nested-cv-shap/
├── config.example.json     # shared config (same keys for Python and R)
├── labels.example.json     # optional pretty feature labels (both figure scripts)
├── python/
│   ├── nested_cv_pipeline.py
│   ├── shap_figures.py
│   └── requirements.txt
└── r/
    ├── nested_cv_pipeline.R
    └── shap_figures.R
```

## What the pipeline does
* **Outer loop**: repeated stratified K-fold; the test fold is used *only* for evaluation.
* **Inner loop**: tunes hyper-parameters and produces out-of-fold predictions, used for Platt
  recalibration and the decision threshold (fixed sensitivity, or Youden's J).
* Imputation (median + missing indicators) is learned on training data only.
* Bootstrap 95% CIs, calibration slope / intercept, per-fold thresholds, SHAP stability.

| Model | Python | R |
|---|:--:|:--:|
| `Baseline` (logistic on one feature) | ✓ | ✓ |
| `ElasticNet` | ✓ (scikit-learn) | ✓ (glmnet) |
| `XGBoost` (optional) | ✓ | ✓ |
| `RandomForest` | ✓ | – |

## Quick start (synthetic data)
```bash
# Python
pip install -r python/requirements.txt
python python/nested_cv_pipeline.py --demo --smoke
python python/shap_figures.py --out output

# R
Rscript r/nested_cv_pipeline.R --demo --smoke --out output_r
Rscript r/shap_figures.R --out output_r
```

## Your own data
Predictors must be numeric (encode categoricals first). Without `--predictors`, all columns
except the target are used.
```bash
python python/nested_cv_pipeline.py --config config.example.json
Rscript r/nested_cv_pipeline.R      --config config.example.json
# or purely via flags:
python python/nested_cv_pipeline.py --data data.csv --target label --positive 1 \
       --baseline-feature age --rule-feature age --rule-cutoffs 50 60
```
CLI flags override the config file, which overrides built-in defaults.

## Figures
Both figure scripts offer the same options: top-N or chosen features, grid columns,
labels file, reference lines, formats and DPI.
```bash
python python/shap_figures.py --out output --n-features 6 --ncols 2 --labels labels.example.json
Rscript r/shap_figures.R      --out output --n-features 6 --ncols 2 --labels labels.example.json
```

| | Python `shap_figures.py` | R `shap_figures.R` |
|---|---|---|
| Summary plot | SHAP violin | coloured beeswarm |
| Dependence colour | SHAP's own interaction colouring | feature-value percentile |
| Trend curve | none | red LOESS (`--no-smooth` to remove) |
| Extras | `--sv-key` to pick another model | `--individual` one file per feature |

## Interchange between languages
Each pipeline writes `output/_local_only/shap_values_long.csv`
(`row, feature, feature_value, shap_value`). Either figure script can read it:
```bash
python python/shap_figures.py --long-csv output_r/_local_only/shap_values_long.csv
Rscript r/shap_figures.R      --input output/_local_only/shap_values_long.csv
```
(The Python pipeline also writes `results_bundle.npz`.)

## Outputs
Aggregate CSVs: `performance_summary`, `performance_by_repeat`, `model_differences`,
`calibration_summary`, `threshold_summary`, `per_fold_thresholds_and_hyperparameters`,
`shap_importance_stability`, `elasticnet_final_coefficients`, `simple_rules_performance`,
plus `results_summary.txt`, `config_used.json`, `session_info.txt`. The R pipeline also
saves `calibration_plot.png` and `roc_plot.png`.

## Notes
* **Privacy**: `output/_local_only/` holds row-level data. It is git-ignored; never upload it.
* Python and R use different random-number generators and fold assignments, so numbers agree
  closely but not exactly across languages.
* Final models fitted on all data are for interpretation (SHAP, coefficients) only.
* SHAP scales: XGBoost / ElasticNet = log-odds; Python RandomForest = probability.
* R elastic net: `ENET_CS` uses scikit-learn's `C`; it is converted to glmnet's penalty as
  `lambda = 1 / (C * n_train)` so grids mean the same in both languages.
* R parallelism uses a PSOCK cluster (works on Windows); run the scripts with `Rscript`.
* Released under the MIT License (see `LICENSE`). If you use this code, please cite the article above (see `CITATION.cff`).

## Community Contributions and Feedback

We hope that making this code publicly available will help other researchers and scientific communities benefit from these methods and incorporate them into their own research projects. We also welcome feedback, suggestions, and contributions from researchers and domain experts.

If you identify any issues, opportunities for improvement, or potential modifications that could enhance the code's functionality, performance, or reproducibility, we would greatly appreciate it if you shared your suggestions with us (please open a GitHub Issue or Pull Request). Your feedback and contributions are valuable in helping us improve and further develop this framework.
