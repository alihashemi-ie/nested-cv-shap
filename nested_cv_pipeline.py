#!/usr/bin/env python3
"""
nested_cv_pipeline.py
=====================
Nested, repeated, stratified cross-validation for **binary classification on
tabular data** (clinical prediction models, risk scores, screening models, ...).

Models (choose any subset with ``MODELS``)
  Baseline     logistic regression on ONE feature (``BASELINE_FEATURE``)
  ElasticNet   penalised logistic regression on all predictors
  XGBoost      shallow, regularised gradient boosting
  RandomForest random forest (median imputation + missing indicators)
  (+ optional simple threshold rules "feature > cutoff", reported separately)

Leakage control
  * Outer loop : repeated stratified K-fold. The outer test fold is used ONLY
                 to evaluate (never for tuning, calibration or thresholding).
  * Inner loop : inside every outer-training set, stratified K-fold tunes the
                 hyper-parameters and yields out-of-fold predictions. Those are
                 used to fit a Platt recalibration and to choose the decision
                 threshold, which is then applied ONCE to the outer test fold.
  * Imputation : medians (+ missing indicators) are learned on training data
                 only. XGBoost handles NaN natively.

Privacy
  All CSV outputs are aggregate. Only ``<out>/_local_only/results_bundle.npz``
  holds row-level data (needed by shap_figures.py). Never commit or upload it.

Usage
  python nested_cv_pipeline.py --demo --smoke                    # synthetic data
  python nested_cv_pipeline.py --data data.csv --target label --positive 1
  python nested_cv_pipeline.py --config config.json
  python nested_cv_pipeline.py --config config.json --smoke --n-jobs 4

Command-line options override values in the config file; the config file
overrides the defaults in ``DEFAULTS`` below.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:  # XGBoost is optional
    import xgboost as xgb
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    xgb = None
    XGBClassifier = None

# ------------------------------ CONFIGURATION --------------------------------
DEFAULTS = dict(
    # ---- data ----
    DATA_PATH=None,                 # .csv / .tsv / .xlsx / .xls, one row per sample
    SHEET=0,                        # sheet name or index (Excel only)
    NA_STRINGS=["", "NA", "N/A"],   # cell contents treated as missing
    TARGET="target",                # outcome column
    POSITIVE_VALUES=["1"],          # value(s) of TARGET meaning "positive class"
    PREDICTORS=None,                # list of numeric columns; None = all except TARGET
    BASELINE_FEATURE=None,          # column for the single-feature baseline model
    RULE_FEATURE=None,              # column for simple rules "feature > cutoff"
    RULE_CUTOFFS=[],                # e.g. [4, 5]

    # ---- models & tuning ----
    MODELS=["Baseline", "ElasticNet", "XGBoost", "RandomForest"],
    N_XGB_CONFIGS=24,               # random XGBoost configs tried per outer fold
    N_RF_CONFIGS=12,                # random forest configs tried per outer fold
    RF_N_TREES=300,
    ENET_L1_RATIOS=[0.0, 0.5, 1.0], # ridge, elastic net, lasso
    ENET_CS=[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0],

    # ---- resampling ----
    SEED=123,
    OUTER_K=5,
    OUTER_REPEATS=20,
    INNER_K=5,
    B_BOOT=1000,                    # bootstrap resamples for 95% CIs
    B_COEF=300,                     # bootstrap refits for elastic-net coefficient CIs

    # ---- decision threshold ----
    THRESHOLD_RULE="sensitivity",   # "sensitivity" (keep TARGET_SENS in inner OOF) or "youden"
    TARGET_SENS=0.90,

    # ---- misc ----
    OUT_DIR="output",
    N_JOBS=-1,                      # parallel workers (-1 = all cores)
    WRITE_PATIENT_LEVEL=False,      # also write row-level OOF predictions to CSV
)
SMOKE = dict(OUTER_REPEATS=2, B_BOOT=100, N_XGB_CONFIGS=6, B_COEF=30, N_RF_CONFIGS=4,
             RF_N_TREES=100, ENET_CS=[0.01, 0.1, 1.0], ENET_L1_RATIOS=[0.0, 0.5])
# -----------------------------------------------------------------------------

METRICS = ["AUC", "Sensitivity", "Specificity", "PPV", "NPV", "MCC", "F1",
           "BalancedAccuracy", "Brier"]
ALL_MODELS = ["Baseline", "ElasticNet", "XGBoost", "RandomForest"]

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
try:
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except Exception:  # pragma: no cover
    pass


# =============================================================================
# 1) Configuration & data
# =============================================================================
def load_config_file(path):
    """Read a JSON (or YAML, if PyYAML is installed) config file."""
    ext = os.path.splitext(path)[1].lower()
    with open(path, encoding="utf-8") as fh:
        if ext in (".yml", ".yaml"):
            import yaml
            raw = yaml.safe_load(fh)
        else:
            raw = json.load(fh)
    raw = {str(k).upper(): v for k, v in (raw or {}).items()}
    unknown = sorted(set(raw) - set(DEFAULTS))
    if unknown:
        sys.exit(f"Unknown config key(s): {unknown}\nValid keys: {sorted(DEFAULTS)}")
    return raw


def make_demo(n=600, n_features=8, prevalence=0.15, seed=0):
    """Synthetic data (NOT real). The first 4 features are informative."""
    from sklearn.datasets import make_classification
    X, y = make_classification(
        n_samples=n, n_features=n_features, n_informative=4, n_redundant=0,
        weights=[1 - prevalence], flip_y=0.03, class_sep=0.8, shuffle=False,
        random_state=seed)
    rng = np.random.default_rng(seed)
    cols = [f"feature_{i + 1:02d}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=cols)
    for c in cols[-3:]:                           # inject some missingness
        df.loc[rng.random(n) < 0.05, c] = np.nan
    df["outcome"] = y
    return df


def _norm_val(v):
    try:
        f = float(v)
        return str(int(f)) if f.is_integer() else str(f)
    except (TypeError, ValueError):
        return str(v).strip().lower()


def _read_table(path, sheet, na_values):
    low = path.lower()
    if low.endswith((".xlsx", ".xls")):
        return pd.read_excel(path, sheet_name=sheet, na_values=na_values)
    sep = "\t" if low.endswith((".tsv", ".tab")) else None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc, sep=sep, engine="python", na_values=na_values)
        except (UnicodeDecodeError, UnicodeError):
            continue
    sys.exit("Could not read the file; re-save it as 'CSV UTF-8'.")


def load_data(cfg, demo=False):
    """Return (X DataFrame of numeric predictors, y as 0/1 array)."""
    if demo:
        df = make_demo(seed=cfg["SEED"])
        cfg["TARGET"], cfg["POSITIVE_VALUES"], cfg["PREDICTORS"] = "outcome", ["1"], None
        if cfg["BASELINE_FEATURE"] is None:
            cfg["BASELINE_FEATURE"] = "feature_01"
        print("DEMO MODE: synthetic data.")
    else:
        if not cfg["DATA_PATH"]:
            sys.exit("No data file given. Use --data PATH, DATA_PATH in a config, or --demo.")
        df = _read_table(cfg["DATA_PATH"], cfg["SHEET"], cfg["NA_STRINGS"])

    df.columns = [str(c).strip() for c in df.columns]
    df = df.replace(r"^\s*$", np.nan, regex=True)
    target = cfg["TARGET"]
    if target not in df.columns:
        sys.exit(f"Target column '{target}' not found.\nFound: {list(df.columns)}")

    predictors = cfg["PREDICTORS"] or [c for c in df.columns if c != target]
    missing = [c for c in predictors if c not in df.columns]
    if missing:
        sys.exit(f"Predictor column(s) not found: {missing}\nFound: {list(df.columns)}")
    df = df[list(predictors) + [target]].copy()

    print(f"Distinct values of outcome '{target}' (check which one is the positive class):")
    print(df[target].value_counts(dropna=False).to_string())
    df = df[df[target].notna()].reset_index(drop=True)
    pos = {_norm_val(v) for v in cfg["POSITIVE_VALUES"]}
    y = df[target].map(_norm_val).isin(pos).astype(int).to_numpy()
    if y.sum() == 0:
        sys.exit("POSITIVE_VALUES matches no row. Set it to the value(s) of the positive class.")
    if y.sum() == len(y):
        sys.exit("All rows are positive; check POSITIVE_VALUES.")

    Xdf = df[list(predictors)].copy()
    na_before = Xdf.isna().sum()
    Xdf = Xdf.apply(pd.to_numeric, errors="coerce")
    bad = Xdf.columns[Xdf.isna().sum() > na_before].tolist()
    if bad:
        sys.exit(f"Non-numeric entries (text, decimal comma, ...) in: {bad}. "
                 "Recode / one-hot encode them, or remove them via PREDICTORS.")
    const = [c for c in Xdf.columns if Xdf[c].nunique(dropna=True) <= 1]
    for special in ("BASELINE_FEATURE", "RULE_FEATURE"):
        if cfg[special] and cfg[special] in const:
            sys.exit(f"{special} '{cfg[special]}' is constant or empty.")
    if const:
        print("Dropping constant / empty columns:", const)
        Xdf = Xdf.drop(columns=const)
    for special in ("BASELINE_FEATURE", "RULE_FEATURE"):
        if cfg[special] and cfg[special] not in Xdf.columns:
            sys.exit(f"{special} '{cfg[special]}' is not among the predictors.")
    return Xdf, y


# =============================================================================
# 2) Helpers
# =============================================================================
def auc_fast(y, s):
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _div(a, b):
    return np.nan if b == 0 else a / b


def class_metrics(y, p, yhat):
    tp = float(np.sum((yhat == 1) & (y == 1)))
    tn = float(np.sum((yhat == 0) & (y == 0)))
    fp = float(np.sum((yhat == 1) & (y == 0)))
    fn = float(np.sum((yhat == 0) & (y == 1)))
    sens, spec = _div(tp, tp + fn), _div(tn, tn + fp)
    ppv, npv = _div(tp, tp + fp), _div(tn, tn + fn)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.nan if den == 0 else (tp * tn - fp * fn) / den
    f1 = _div(2 * tp, 2 * tp + fp + fn)
    return np.array([auc_fast(y, p), sens, spec, ppv, npv, mcc, f1,
                     (sens + spec) / 2, np.mean((p - y) ** 2)])


def logit(p):
    # plain function (not a scipy ufunc) so it pickles cleanly to joblib workers
    return np.log(p) - np.log1p(-p)


def clip01(p, eps=1e-6):
    return np.clip(p, eps, 1 - eps)


def fit_platt(y, p):
    return LogisticRegression(C=1e6, max_iter=1000).fit(logit(clip01(p)).reshape(-1, 1), y)


def apply_platt(fit, p):
    return fit.predict_proba(logit(clip01(p)).reshape(-1, 1))[:, 1]


def choose_threshold(y, p, rule, target):
    if rule == "sensitivity":
        pos = np.sort(p[y == 1])
        k = int(np.floor(len(pos) * (1 - target) + 1e-9))
        return float(pos[min(k, len(pos) - 1)])
    cand = np.unique(p)                                   # Youden's J
    pos, neg = p[y == 1], p[y == 0]
    j = [np.mean(pos >= t) + np.mean(neg < t) - 1 for t in cand]
    return float(cand[int(np.argmax(j))])


def oof_generic(fit_basic, Xtr, ytr, inner, **kw):
    oof = np.full(len(ytr), np.nan)
    for tr, te in inner:
        oof[te] = fit_basic(Xtr[tr], ytr[tr], **kw)(Xtr[te])
    return oof


# =============================================================================
# 3) Models. Each fit_* returns dict(predict, oof, info, model)
# =============================================================================
def _baseline_basic(Xtr, ytr, idx):
    v = Xtr[:, idx].copy()
    med = np.nanmedian(v)
    v[np.isnan(v)] = med
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(v.reshape(-1, 1), ytr)

    def predict(Xn):
        e = Xn[:, idx].copy()
        e[np.isnan(e)] = med
        return lr.predict_proba(e.reshape(-1, 1))[:, 1]
    return predict


def fit_baseline(Xtr, ytr, inner, ctx):
    idx = ctx["baseline_idx"]
    return dict(predict=_baseline_basic(Xtr, ytr, idx),
                oof=oof_generic(_baseline_basic, Xtr, ytr, inner, idx=idx),
                info={}, model=None)


def _make_enet(l1, C, seed):
    if l1 == 0:
        lr = LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=5000)
    elif l1 == 1:
        lr = LogisticRegression(penalty="l1", C=C, solver="saga", max_iter=5000,
                                tol=1e-3, random_state=seed)
    else:
        lr = LogisticRegression(penalty="elasticnet", l1_ratio=l1, C=C, solver="saga",
                                max_iter=5000, tol=1e-3, random_state=seed)
    return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                     ("sc", StandardScaler()), ("lr", lr)])


def fit_enet(Xtr, ytr, inner, ctx):
    cfg = ctx["cfg"]
    seed = cfg["SEED"]
    best = None
    for l1 in cfg["ENET_L1_RATIOS"]:
        for C in cfg["ENET_CS"]:
            oof = np.full(len(ytr), np.nan)
            for tr, te in inner:
                oof[te] = _make_enet(l1, C, seed).fit(Xtr[tr], ytr[tr]).predict_proba(Xtr[te])[:, 1]
            ll = log_loss(ytr, clip01(oof))
            if best is None or ll < best["ll"]:
                best = dict(ll=ll, l1=l1, C=C, oof=oof)
    final = _make_enet(best["l1"], best["C"], seed).fit(Xtr, ytr)
    return dict(predict=lambda Xn: final.predict_proba(Xn)[:, 1], oof=best["oof"],
                info=dict(enet_l1_ratio=best["l1"], enet_C=best["C"]), model=final)


def make_xgb_grid(cfg, n_pos, n_neg):
    ratio = n_neg / n_pos
    spw = sorted({1.0, round(float(np.sqrt(ratio)), 2), round(float(ratio), 2)})
    grid = [dict(max_depth=d, min_child_weight=mcw, subsample=0.8, colsample_bytree=cs,
                 reg_lambda=lam, spw=s, n_estimators=ne, learning_rate=0.05)
            for d in (1, 2, 3) for mcw in (1, 5) for cs in (0.6, 1.0)
            for lam in (1, 10) for s in spw for ne in (50, 150, 300)]
    rng = np.random.default_rng(cfg["SEED"])
    idx = rng.permutation(len(grid))[:min(cfg["N_XGB_CONFIGS"], len(grid))]
    return [grid[i] for i in idx]


def _xgb_once(Xtr, ytr, c, seed):
    return XGBClassifier(
        objective="binary:logistic", eval_metric="logloss",
        max_depth=c["max_depth"], min_child_weight=c["min_child_weight"],
        subsample=c["subsample"], colsample_bytree=c["colsample_bytree"],
        reg_lambda=c["reg_lambda"], scale_pos_weight=c["spw"],
        n_estimators=c["n_estimators"], learning_rate=c["learning_rate"],
        tree_method="hist", n_jobs=1, random_state=seed, verbosity=0).fit(Xtr, ytr)


def _tune_by_auc(grid, once, Xtr, ytr, inner):
    best_auc, best_i, best_oof = -np.inf, None, None
    for i, c in enumerate(grid):
        oof = np.full(len(ytr), np.nan)
        for tr, te in inner:
            oof[te] = once(Xtr[tr], ytr[tr], c).predict_proba(Xtr[te])[:, 1]
        a = auc_fast(ytr, oof)
        if not np.isnan(a) and a > best_auc:
            best_auc, best_i, best_oof = a, i, oof
    if best_i is None:
        sys.exit("Tuning failed: no configuration produced a valid AUC.")
    return best_i, best_oof


def fit_xgb(Xtr, ytr, inner, ctx):
    seed = ctx["cfg"]["SEED"]
    grid = ctx["xgb_grid"]
    i, oof = _tune_by_auc(grid, lambda X, y, c: _xgb_once(X, y, c, seed), Xtr, ytr, inner)
    final = _xgb_once(Xtr, ytr, grid[i], seed)
    return dict(predict=lambda Xn: final.predict_proba(Xn)[:, 1], oof=oof,
                info={f"xgb_{k}": v for k, v in grid[i].items()}, model=final)


def xgb_contrib(model, X):
    """Exact TreeSHAP (log-odds) from xgboost itself; last column is the bias."""
    return model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]


def make_rf_grid(cfg):
    grid = [dict(max_depth=d, min_samples_leaf=l, max_features=mf, class_weight=cw)
            for d in (3, 5, None) for l in (3, 5, 10, 20) for mf in ("sqrt", 0.5)
            for cw in (None, "balanced_subsample")]
    rng = np.random.default_rng(cfg["SEED"] + 1)
    idx = rng.permutation(len(grid))[:min(cfg["N_RF_CONFIGS"], len(grid))]
    return [grid[i] for i in idx]


def _rf_once(Xtr, ytr, c, seed, n_trees):
    return Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("rf", RandomForestClassifier(
            n_estimators=n_trees, max_depth=c["max_depth"],
            min_samples_leaf=c["min_samples_leaf"], max_features=c["max_features"],
            class_weight=c["class_weight"], n_jobs=1, random_state=seed))]).fit(Xtr, ytr)


def fit_rf(Xtr, ytr, inner, ctx):
    cfg = ctx["cfg"]
    seed, nt = cfg["SEED"], cfg["RF_N_TREES"]
    grid = ctx["rf_grid"]
    i, oof = _tune_by_auc(grid, lambda X, y, c: _rf_once(X, y, c, seed, nt), Xtr, ytr, inner)
    final = _rf_once(Xtr, ytr, grid[i], seed, nt)
    return dict(predict=lambda Xn: final.predict_proba(Xn)[:, 1], oof=oof,
                info={f"rf_{k}": ("none" if v is None else v) for k, v in grid[i].items()},
                model=final)


FIT = {"Baseline": fit_baseline, "ElasticNet": fit_enet,
       "XGBoost": fit_xgb, "RandomForest": fit_rf}


# =============================================================================
# 4) One outer fold (runs in a worker process)
# =============================================================================
def run_task(r, k, tr, te, X, y, ctx):
    cfg = ctx["cfg"]
    Xtr, ytr, Xte = X[tr], y[tr], X[te]
    skf = StratifiedKFold(cfg["INNER_K"], shuffle=True,
                          random_state=cfg["SEED"] * 1000 + r * 10 + k)
    inner = list(skf.split(Xtr, ytr))
    out = {}
    for m in ctx["models"]:
        res = FIT[m](Xtr, ytr, inner, ctx)
        cal = fit_platt(ytr, res["oof"])                 # recalibration: inner OOF only
        thr = choose_threshold(ytr, apply_platt(cal, res["oof"]),
                               cfg["THRESHOLD_RULE"], cfg["TARGET_SENS"])
        p_te = apply_platt(cal, res["predict"](Xte))     # outer test fold used once, here
        item = dict(p=p_te, yhat=(p_te >= thr).astype(int), thr=thr, info=res["info"])
        if m == "XGBoost":
            item["shap"] = np.abs(xgb_contrib(res["model"], Xte)).mean(axis=0)
        out[m] = item
    return r, k, te, out


# =============================================================================
# 5) Main
# =============================================================================
def build_parser():
    ap = argparse.ArgumentParser(
        description="Nested repeated stratified CV for binary classification.")
    ap.add_argument("--config", help="JSON/YAML config file (keys as in DEFAULTS)")
    ap.add_argument("--data", help="path to .csv/.tsv/.xlsx/.xls")
    ap.add_argument("--sheet", help="Excel sheet name or index")
    ap.add_argument("--target", help="outcome column")
    ap.add_argument("--positive", nargs="+", help="value(s) meaning the positive class")
    ap.add_argument("--predictors", nargs="+", help="predictor columns (default: all others)")
    ap.add_argument("--baseline-feature", help="column for the single-feature baseline model")
    ap.add_argument("--rule-feature", help="column for simple 'feature > cutoff' rules")
    ap.add_argument("--rule-cutoffs", nargs="+", type=float, help="cutoffs for the rules")
    ap.add_argument("--models", nargs="+", choices=ALL_MODELS, help="models to run")
    ap.add_argument("--out", help="output directory")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--n-jobs", type=int, help="parallel workers")
    ap.add_argument("--demo", action="store_true", help="use synthetic data")
    ap.add_argument("--smoke", action="store_true", help="quick check run")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)

    cfg = {k: (list(v) if isinstance(v, list) else v) for k, v in DEFAULTS.items()}
    if args.config:
        cfg.update(load_config_file(args.config))
    cli = dict(DATA_PATH=args.data, TARGET=args.target, POSITIVE_VALUES=args.positive,
               PREDICTORS=args.predictors, BASELINE_FEATURE=args.baseline_feature,
               RULE_FEATURE=args.rule_feature, RULE_CUTOFFS=args.rule_cutoffs,
               MODELS=args.models, OUT_DIR=args.out, SEED=args.seed, N_JOBS=args.n_jobs)
    if args.sheet is not None:
        cli["SHEET"] = int(args.sheet) if args.sheet.isdigit() else args.sheet
    cfg.update({k: v for k, v in cli.items() if v is not None})
    if args.smoke:
        cfg.update(SMOKE)
    if cfg["THRESHOLD_RULE"] == "sens":                  # backward-compatible alias
        cfg["THRESHOLD_RULE"] = "sensitivity"
    if cfg["THRESHOLD_RULE"] not in ("sensitivity", "youden"):
        sys.exit("THRESHOLD_RULE must be 'sensitivity' or 'youden'.")

    os.makedirs(cfg["OUT_DIR"], exist_ok=True)
    out = lambda name: os.path.join(cfg["OUT_DIR"], name)
    t0 = time.time()

    Xdf, y = load_data(cfg, demo=args.demo)
    feat = list(Xdf.columns)
    X = Xdf.to_numpy(dtype=float)
    n, n_pos = len(y), int(y.sum())
    n_neg = n - n_pos

    models = [m for m in ALL_MODELS if m in cfg["MODELS"]]
    if "Baseline" in models and not cfg["BASELINE_FEATURE"]:
        print("No BASELINE_FEATURE given: skipping the Baseline model.")
        models.remove("Baseline")
    if "XGBoost" in models and xgb is None:
        sys.exit("XGBoost requested but not installed (pip install xgboost), "
                 "or remove it from MODELS.")
    if not models:
        sys.exit("No models to run.")

    print(f"\nN = {n} | positives = {n_pos} ({100 * n_pos / n:.1f}%) | negatives = {n_neg} | "
          f"predictors = {len(feat)}")
    print("Predictors:", ", ".join(feat))
    pd.DataFrame({"variable": feat, "pct_missing": (100 * Xdf.isna().mean()).round(1).values}
                 ).to_csv(out("data_audit_missingness.csv"), index=False)

    ctx = dict(cfg=cfg, models=models,
               baseline_idx=feat.index(cfg["BASELINE_FEATURE"]) if cfg["BASELINE_FEATURE"] else None,
               xgb_grid=make_xgb_grid(cfg, n_pos, n_neg) if "XGBoost" in models else None,
               rf_grid=make_rf_grid(cfg) if "RandomForest" in models else None)
    R = cfg["OUTER_REPEATS"]
    print(f"Models: {', '.join(models)}")
    print(f"Nested CV: {R} repeats x {cfg['OUTER_K']} outer folds, inner {cfg['INNER_K']} folds")

    tasks = []
    for r in range(R):
        skf = StratifiedKFold(cfg["OUTER_K"], shuffle=True, random_state=cfg["SEED"] + r)
        for k, (tr, te) in enumerate(skf.split(X, y)):
            tasks.append((r, k, tr, te))
    results = Parallel(n_jobs=cfg["N_JOBS"], verbose=5)(
        delayed(run_task)(r, k, tr, te, X, y, ctx) for r, k, tr, te in tasks)

    P = {m: np.full((n, R), np.nan) for m in models}
    YH = {m: np.full((n, R), -1) for m in models}
    fold_rows, shap_rows = [], []
    for r, k, te, o in results:
        for m in models:
            P[m][te, r] = o[m]["p"]
            YH[m][te, r] = o[m]["yhat"]
            fold_rows.append(dict(repeat_id=r + 1, fold=k + 1, model=m,
                                  threshold=o[m]["thr"], **o[m]["info"]))
        if "XGBoost" in o:
            for f, v in zip(feat, o["XGBoost"]["shap"]):
                shap_rows.append(dict(repeat_id=r + 1, fold=k + 1, feature=f, mean_abs_shap=v))

    # ---------------- performance ----------------
    def metrics_over_repeats(idx, m):
        return np.array([class_metrics(y[idx], P[m][idx, r], YH[m][idx, r])
                         for r in range(R)]).T            # (n_metrics, R)

    all_idx = np.arange(n)
    M_all = {m: metrics_over_repeats(all_idx, m) for m in models}
    point = {m: np.nanmean(M_all[m], axis=1) for m in models}

    pd.DataFrame([dict(Model=m, Repeat=r + 1, **dict(zip(METRICS, M_all[m][:, r])))
                  for m in models for r in range(R)]).to_csv(
        out("performance_by_repeat.csv"), index=False)

    print(f"\nBootstrap ({cfg['B_BOOT']} resamples)...")
    rng = np.random.default_rng(cfg["SEED"] + 999)
    boot = np.full((cfg["B_BOOT"], len(METRICS), len(models)), np.nan)
    for b in range(cfg["B_BOOT"]):
        idx = rng.integers(0, n, n)
        for j, m in enumerate(models):
            boot[b, :, j] = np.nanmean(metrics_over_repeats(idx, m), axis=1)

    summ = []
    for j, m in enumerate(models):
        for i, mt in enumerate(METRICS):
            lo, hi = np.nanpercentile(boot[:, i, j], [2.5, 97.5])
            summ.append(dict(Model=m, Metric=mt, Estimate=point[m][i], Lower95=lo, Upper95=hi,
                             MinOverRepeats=np.nanmin(M_all[m][i]),
                             MedianOverRepeats=np.nanmedian(M_all[m][i]),
                             MaxOverRepeats=np.nanmax(M_all[m][i])))
    summ = pd.DataFrame(summ)
    summ.to_csv(out("performance_summary.csv"), index=False)

    diffs = []                                            # every pair, later minus earlier
    for ja in range(len(models)):
        for jb in range(ja):
            a, b = models[ja], models[jb]
            for mt in ("AUC", "Brier"):
                i = METRICS.index(mt)
                d = boot[:, i, ja] - boot[:, i, jb]
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                diffs.append(dict(Comparison=f"{a} minus {b}", Metric=mt,
                                  Difference=point[a][i] - point[b][i], Lower95=lo, Upper95=hi))
    if diffs:
        pd.DataFrame(diffs).to_csv(out("model_differences.csv"), index=False)

    # ---------------- simple threshold rules (optional) ----------------
    if cfg["RULE_FEATURE"] and cfg["RULE_CUTOFFS"]:
        fi = feat.index(cfg["RULE_FEATURE"])
        v_all = X[:, fi]
        keep = ~np.isnan(v_all)
        y_r, v = y[keep], v_all[keep]
        brng = np.random.default_rng(cfg["SEED"] + 4242)
        rboot = [brng.integers(0, len(y_r), len(y_r)) for _ in range(cfg["B_BOOT"])]
        rows = []
        for cut in cfg["RULE_CUTOFFS"]:
            def rule_m(ix, cut=cut):
                return class_metrics(y_r[ix], np.zeros(len(ix)), (v[ix] > cut).astype(int))
            est = rule_m(np.arange(len(y_r)))
            bs = np.array([rule_m(ix) for ix in rboot])
            for mt in ("Sensitivity", "Specificity", "PPV", "NPV", "MCC", "F1",
                       "BalancedAccuracy"):
                i = METRICS.index(mt)
                lo, hi = np.nanpercentile(bs[:, i], [2.5, 97.5])
                rows.append(dict(Rule=f"{cfg['RULE_FEATURE']} > {cut:g}", Metric=mt,
                                 Estimate=est[i], Lower95=lo, Upper95=hi))
        ab = [auc_fast(y_r[ix], v[ix]) for ix in rboot]
        lo, hi = np.nanpercentile(ab, [2.5, 97.5])
        rows.append(dict(Rule=f"{cfg['RULE_FEATURE']} as continuous score", Metric="AUC",
                         Estimate=auc_fast(y_r, v), Lower95=lo, Upper95=hi))
        pd.DataFrame(rows).to_csv(out("simple_rules_performance.csv"), index=False)

    # ---------------- calibration ----------------
    def calib_stats(yv, p):
        z = logit(clip01(p))
        slope = LogisticRegression(C=1e6, max_iter=1000).fit(z.reshape(-1, 1), yv).coef_[0, 0]
        try:
            citl = brentq(lambda a: np.sum(yv - expit(a + z)), -10, 10)
        except ValueError:
            citl = np.nan
        return slope, citl

    cal_rows = []
    for m in models:
        v = np.array([calib_stats(y, P[m][:, r]) for r in range(R)])
        cal_rows.append(dict(Model=m, CalibrationSlope=v[:, 0].mean(),
                             CalibrationInTheLarge=np.nanmean(v[:, 1])))
    pd.DataFrame(cal_rows).to_csv(out("calibration_summary.csv"), index=False)

    fl = pd.DataFrame(fold_rows)
    fl.to_csv(out("per_fold_thresholds_and_hyperparameters.csv"), index=False)
    fl.groupby("model")["threshold"].agg(["median", "min", "max"]).reset_index().to_csv(
        out("threshold_summary.csv"), index=False)
    if cfg["WRITE_PATIENT_LEVEL"]:
        pd.DataFrame({"outcome": y, **{m: P[m].mean(axis=1) for m in models}}).to_csv(
            out("row_level_oof_predictions.csv"), index_label="row")

    # ---------------- SHAP stability across outer folds (XGBoost) ----------------
    if shap_rows:
        sh = pd.DataFrame(shap_rows)
        sh["rank"] = sh.groupby(["repeat_id", "fold"])["mean_abs_shap"].rank(ascending=False)
        imp = sh.groupby("feature").agg(mean_abs_shap=("mean_abs_shap", "mean"),
                                        sd_across_folds=("mean_abs_shap", "std"),
                                        median_rank=("rank", "median")).reset_index()
        top3 = sh.assign(t=sh["rank"] <= 3).groupby("feature")["t"].mean()
        imp["prop_in_top3"] = top3.reindex(imp["feature"]).to_numpy()
        imp.sort_values("mean_abs_shap", ascending=False).to_csv(
            out("shap_importance_stability.csv"), index=False)

    # ---------------- final models on ALL data (interpretation only) ----------------
    inner_all = list(StratifiedKFold(cfg["INNER_K"], shuffle=True,
                                     random_state=cfg["SEED"] + 7).split(X, y))
    final = {m: FIT[m](X, y, inner_all, ctx)
             for m in ("XGBoost", "ElasticNet", "RandomForest") if m in models}
    extra = {}

    if "ElasticNet" in final:
        pipe = final["ElasticNet"]["model"]
        names = list(pipe.named_steps["imp"].get_feature_names_out(feat))
        coef = pipe.named_steps["lr"].coef_[0]
        scale = pipe.named_steps["sc"].scale_
        info = final["ElasticNet"]["info"]
        brng2 = np.random.default_rng(cfg["SEED"] + 31)
        cb = []
        for _ in range(cfg["B_COEF"]):
            ix = brng2.integers(0, n, n)
            if y[ix].sum() == 0:
                continue
            mb = _make_enet(info["enet_l1_ratio"], info["enet_C"], cfg["SEED"]).fit(X[ix], y[ix])
            nb = list(mb.named_steps["imp"].get_feature_names_out(feat))
            cb.append(pd.Series(mb.named_steps["lr"].coef_[0], index=nb)
                      .reindex(names).fillna(0).to_numpy())
        lo_c, hi_c = np.percentile(np.array(cb), [2.5, 97.5], axis=0)
        pd.DataFrame({"variable": names, "coef_per_SD": coef,
                      "coef_per_SD_lo95": lo_c, "coef_per_SD_hi95": hi_c,
                      "odds_ratio_per_SD": np.exp(coef),
                      "odds_ratio_per_SD_lo95": np.exp(lo_c),
                      "odds_ratio_per_SD_hi95": np.exp(hi_c),
                      "coef_per_unit": coef / scale,
                      "odds_ratio_per_unit": np.exp(coef / scale)}
                     ).to_csv(out("elasticnet_final_coefficients.csv"), index=False)
        try:  # exact linear SHAP (log-odds) = coefficient x standardised value
            Zs = pipe.named_steps["sc"].transform(pipe.named_steps["imp"].transform(X))
            extra["sv_enet"] = Zs[:, :len(feat)] * coef[:len(feat)]
        except Exception as e:
            print("Elastic-net SHAP skipped:", e)

    if "RandomForest" in final:
        try:  # TreeSHAP via the `shap` package (probability scale)
            import shap
            rfp = final["RandomForest"]["model"]
            Xi = rfp.named_steps["imp"].transform(X)
            vals = shap.TreeExplainer(rfp.named_steps["rf"]).shap_values(Xi)
            vals = np.asarray(vals[1] if isinstance(vals, list) else vals)
            if vals.ndim == 3:
                vals = vals[:, :, 1]
            extra["sv_rf"] = vals[:, :len(feat)]
        except Exception as e:
            print("Random-forest SHAP skipped (pip install shap):", e)

    # primary SHAP array used by shap_figures.py
    if "XGBoost" in final:
        sv, sv_model = xgb_contrib(final["XGBoost"]["model"], X), "XGBoost"
    elif "sv_enet" in extra:
        sv, sv_model = extra["sv_enet"], "ElasticNet"
    elif "sv_rf" in extra:
        sv, sv_model = extra["sv_rf"], "RandomForest"
    else:
        sv, sv_model = None, "none"

    # ---------------- local bundle (ROW-LEVEL: keep private) ----------------
    bdir = os.path.join(cfg["OUT_DIR"], "_local_only")
    os.makedirs(bdir, exist_ok=True)
    arrays = dict(y=y, X=X, feat=np.array(feat), sv_model=np.array(sv_model),
                  **{f"P_{m}": P[m] for m in models}, **{f"YH_{m}": YH[m] for m in models},
                  **extra)
    if sv is not None:
        arrays["sv"] = sv
    np.savez_compressed(os.path.join(bdir, "results_bundle.npz"), **arrays)
    if sv is not None:   # language-neutral long format, also written by the R pipeline
        pd.DataFrame({"row": np.repeat(np.arange(1, n + 1), len(feat)),
                      "feature": np.tile(feat, n),
                      "feature_value": X.ravel(),
                      "shap_value": np.asarray(sv).ravel()}
                     ).to_csv(os.path.join(bdir, "shap_values_long.csv"), index=False)
    with open(os.path.join(bdir, "README.txt"), "w") as fh:
        fh.write("results_bundle.npz and shap_values_long.csv contain row-level data (predictors, outcome, "
                 "out-of-fold predictions). Keep it private; do NOT upload or commit it.\n")

    # ---------------- text summary ----------------
    def fmt(m, mt):
        r = summ[(summ.Model == m) & (summ.Metric == mt)].iloc[0]
        return f"{r.Estimate:.3f} (95% CI {r.Lower95:.3f}-{r.Upper95:.3f})"

    lines = [
        f"N = {n}; positives = {n_pos} ({100 * n_pos / n:.1f}%); negatives = {n_neg}; "
        f"predictors = {len(feat)}",
        f"Design: {R} x {cfg['OUTER_K']}-fold stratified outer CV, {cfg['INNER_K']}-fold inner CV, "
        f"{cfg['B_BOOT']} bootstrap resamples",
        "Threshold rule: " + cfg["THRESHOLD_RULE"] +
        (f" (target sensitivity {cfg['TARGET_SENS']:.2f} on inner out-of-fold predictions)"
         if cfg["THRESHOLD_RULE"] == "sensitivity" else ""),
        ""]
    for m in models:
        lines += [f"== {m}",
                  f"  AUC {fmt(m, 'AUC')} | Sens {fmt(m, 'Sensitivity')} | Spec {fmt(m, 'Specificity')}",
                  f"  PPV {fmt(m, 'PPV')} | NPV {fmt(m, 'NPV')} | MCC {fmt(m, 'MCC')}",
                  f"  Brier {fmt(m, 'Brier')}"]
    with open(out("results_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    import scipy
    import sklearn
    with open(out("session_info.txt"), "w") as fh:
        fh.write(f"python {sys.version.split()[0]}\nnumpy {np.__version__}\n"
                 f"pandas {pd.__version__}\nscikit-learn {sklearn.__version__}\n"
                 f"scipy {scipy.__version__}\n"
                 + (f"xgboost {xgb.__version__}\n" if xgb else ""))
    with open(out("config_used.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, default=str)

    print("\n" + "\n".join(lines))
    print(f"\nFinished in {(time.time() - t0) / 60:.1f} minutes. Outputs are in '{cfg['OUT_DIR']}/'.")


if __name__ == "__main__":
    main()
