#!/usr/bin/env python3
"""
shap_figures.py
===============
Publication-style SHAP figures from a ``results_bundle.npz`` produced by
``nested_cv_pipeline.py`` (or from any .npz that has the arrays below).

Input (either one)
    --bundle / --out    results_bundle.npz written by nested_cv_pipeline.py
    --long-csv FILE     shap_values_long.csv (columns: row, feature, feature_value,
                        shap_value) written by the Python OR the R pipeline

Required arrays in the bundle
    X     (n_samples, n_features)   feature matrix (NaN allowed)
    feat  (n_features,)             feature names
    sv    (n_samples, n_features)   SHAP values (override the key with --sv-key)

Figures
    shap_violin       SHAP violin summary plot
    shap_dependence   native SHAP dependence plots in a configurable grid

Examples
    python shap_figures.py --out output
    python shap_figures.py --bundle path/to/results_bundle.npz --n-features 9 --ncols 3
    python shap_figures.py --features Age BMI Albumin --labels labels.json
    python shap_figures.py --ref-lines "Thickness=4,5" --formats png pdf tiff --dpi 600
    python shap_figures.py --sv-key sv_rf          # use another model's SHAP array

``labels.json`` is an optional {"column_name": "Pretty label"} mapping.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------------
# Style, labels, saving
# ----------------------------------------------------------------------------
def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "figure.dpi": 100, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,           # editable text in PDF
    })


class Saver:
    """Save a figure in one or more Matplotlib formats, then close it."""

    def __init__(self, folder, formats, dpi):
        self.folder, self.formats, self.dpi = folder, formats, dpi
        os.makedirs(folder, exist_ok=True)

    def __call__(self, fig, name):
        for ext in self.formats:
            ext = ext.lower().lstrip(".")
            kwargs = {"dpi": self.dpi}
            if ext in ("tif", "tiff"):
                kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
            path = os.path.join(self.folder, f"{name}.{ext}")
            fig.savefig(path, **kwargs)
            print(f"  Saved: {path}")
        plt.close(fig)


def make_labeler(labels=None):
    labels = labels or {}
    return lambda feature: labels.get(feature, feature)


# ----------------------------------------------------------------------------
# Data handling
# ----------------------------------------------------------------------------
def load_bundle(path, sv_key="sv"):
    """Load (X, feat, sv) from an .npz bundle."""
    if not os.path.exists(path):
        sys.exit(f"\nERROR: results bundle not found:\n  {path}\n"
                 "Run the pipeline first, or point to it with --bundle / --out.")
    with np.load(path, allow_pickle=False) as b:
        missing = [k for k in ("X", "feat", sv_key) if k not in b.files]
        if missing:
            sys.exit(f"ERROR: missing array(s) {missing} in the bundle.\n"
                     f"Available: {b.files}")
        X = np.asarray(b["X"]).copy()
        feat = [str(f) for f in b["feat"]]
        sv = np.asarray(b[sv_key]).copy()
    return X, feat, sv


def load_long_csv(path):
    """Load (X, feat, sv) from the long-format CSV shared with the R tools."""
    if not os.path.exists(path):
        sys.exit(f"ERROR: file not found: {path}")
    df = pd.read_csv(path)
    missing = {"row", "feature", "feature_value", "shap_value"} - set(df.columns)
    if missing:
        sys.exit(f"ERROR: missing column(s) {sorted(missing)} in {path}")
    feat = list(dict.fromkeys(df["feature"].astype(str)))
    df["feature"] = df["feature"].astype(str)
    X = df.pivot(index="row", columns="feature", values="feature_value")[feat]
    S = df.pivot(index="row", columns="feature", values="shap_value")[feat]
    return X.to_numpy(float), feat, S.to_numpy(float)


def validate_shap_data(X, feat, sv):
    """Return (X as DataFrame, SHAP array) after shape checks."""
    X = np.asarray(X)
    sv = np.asarray(sv)
    if X.ndim != 2:
        raise ValueError("X must be two-dimensional.")
    if X.shape[1] != len(feat):
        raise ValueError(f"X has {X.shape[1]} columns but {len(feat)} feature names.")
    if sv.ndim != 2:
        raise ValueError("Expected a 2D SHAP array (samples, features).")
    X_df = pd.DataFrame(X, columns=feat)
    if sv.shape != X_df.shape:
        raise ValueError(f"SHAP shape {sv.shape} does not match X shape {X_df.shape}.")
    return X_df, sv


def top_features(feat, sv, k):
    """Feature names ranked by mean |SHAP|, top k."""
    order = np.argsort(-np.abs(sv).mean(axis=0))[:k]
    return [feat[i] for i in order]


def parse_ref_lines(specs):
    """['Thickness=4,5', 'Age=65'] -> {'Thickness': [4.0, 5.0], 'Age': [65.0]}"""
    out = {}
    for s in specs or []:
        if "=" not in s:
            sys.exit(f"Bad --ref-lines entry '{s}'. Use FEATURE=v1,v2")
        name, vals = s.split("=", 1)
        out[name.strip()] = [float(v) for v in vals.split(",") if v.strip()]
    return out


def _import_shap():
    try:
        import shap
        return shap
    except ImportError:
        sys.exit("SHAP is not installed. Run: python -m pip install shap")


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def plot_shap_violin(X, feat, sv, save, label=lambda f: f, max_display=12,
                     figsize=(10, 7), name="shap_violin"):
    """SHAP violin summary of the saved SHAP values (no model reload)."""
    shap = _import_shap()
    X_df, shap_values = validate_shap_data(X, feat, sv)
    X_plot = X_df.copy()
    X_plot.columns = [label(f) for f in feat]

    plt.figure(figsize=figsize)
    shap.summary_plot(shap_values, X_plot, plot_type="violin",
                      max_display=min(max_display, len(feat)), show=False)
    fig = plt.gcf()
    fig.set_size_inches(*figsize)
    save(fig, name)


def plot_shap_dependence(X, feat, sv, save, features=None, n_features=6, ncols=2,
                         label=lambda f: f, ref_lines=None, title=None,
                         panel_size=(5.5, 4.3), name="shap_dependence"):
    """
    Native SHAP dependence plots in an auto-sized grid.

    features   explicit list of columns; default = top ``n_features`` by mean |SHAP|
    ref_lines  {feature: [x1, x2, ...]} dotted vertical reference lines
               (e.g. clinical cut-offs). No fitted trend lines are drawn.
    """
    shap = _import_shap()
    X_df, shap_values = validate_shap_data(X, feat, sv)

    if features:
        missing = [f for f in features if f not in feat]
        if missing:
            sys.exit(f"Feature(s) not found: {missing}\nAvailable: {feat}")
    else:
        features = top_features(feat, shap_values, min(n_features, len(feat)))
        print("  Selected features (top mean |SHAP|):", ", ".join(features))

    ncols = max(1, min(ncols, len(features)))
    nrows = math.ceil(len(features) / ncols)
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, constrained_layout=True,
                             figsize=(panel_size[0] * ncols, panel_size[1] * nrows))
    flat = axes.ravel()

    for ax, feature in zip(flat, features):
        shap.dependence_plot(feature, shap_values, X_df, interaction_index="auto",
                             show=False, ax=ax, alpha=0.7, dot_size=18)
        ax.set_title(label(feature))
        ax.set_xlabel(label(feature))
        ax.set_ylabel("SHAP value")
        for x in (ref_lines or {}).get(feature, []):
            ax.axvline(x, color="#555555", linestyle=":", linewidth=1)
    for ax in flat[len(features):]:                       # hide unused panels
        ax.set_visible(False)

    fig.suptitle(title or "SHAP dependence plots", fontsize=14)
    save(fig, name)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description="SHAP violin + dependence figures from a bundle.")
    ap.add_argument("--bundle", help="path to results_bundle.npz "
                                     "(default: <out>/_local_only/results_bundle.npz)")
    ap.add_argument("--long-csv", help="read shap_values_long.csv instead of the .npz bundle")
    ap.add_argument("--out", default="output", help="pipeline output folder (default: output)")
    ap.add_argument("--fig-dir", help="where to write figures (default: <out>/figures)")
    ap.add_argument("--sv-key", default="sv", help="SHAP array key in the bundle (default: sv)")
    ap.add_argument("--features", nargs="+", help="features for the dependence grid")
    ap.add_argument("--n-features", type=int, default=6,
                    help="if --features is omitted, plot the top N by mean |SHAP|")
    ap.add_argument("--ncols", type=int, default=2, help="columns in the dependence grid")
    ap.add_argument("--max-display", type=int, default=12, help="features in the violin plot")
    ap.add_argument("--labels", help="JSON file {column: display label}")
    ap.add_argument("--ref-lines", nargs="+", metavar="FEATURE=v1,v2",
                    help="dotted reference lines, e.g. Thickness=4,5")
    ap.add_argument("--title", help="title of the dependence figure")
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"],
                    help="e.g. png pdf tiff svg")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--skip", nargs="+", choices=["violin", "dependence"], default=[],
                    help="figures to skip")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    set_style()

    if args.long_csv:
        print(f"Loading results from: {args.long_csv}")
        X, feat, sv = load_long_csv(args.long_csv)
    else:
        bundle = args.bundle or os.path.join(args.out, "_local_only", "results_bundle.npz")
        print(f"Loading results from: {bundle}")
        X, feat, sv = load_bundle(bundle, args.sv_key)
    print(f"Samples: {X.shape[0]} | features: {X.shape[1]} | SHAP shape: {sv.shape}")

    labels = None
    if args.labels:
        with open(args.labels, encoding="utf-8") as fh:
            labels = json.load(fh)
    label = make_labeler(labels)

    save = Saver(args.fig_dir or os.path.join(args.out, "figures"), args.formats, args.dpi)

    if "violin" not in args.skip:
        print("\nGenerating SHAP violin summary...")
        plot_shap_violin(X, feat, sv, save, label=label, max_display=args.max_display)
    if "dependence" not in args.skip:
        print("\nGenerating SHAP dependence plots...")
        plot_shap_dependence(X, feat, sv, save, features=args.features,
                             n_features=args.n_features, ncols=args.ncols, label=label,
                             ref_lines=parse_ref_lines(args.ref_lines), title=args.title)
    print("\nFinished.")


if __name__ == "__main__":
    main()
