"""
train_evaluate.py
=================
Model training, temporal probability calibration, evaluation and plotting for
the "Peer-to-Peer Lending Default Risk & Credit Scoring Pipeline".

Responsibilities
----------------
1. Load the cleaned, leakage-free temporal train/test splits produced by
   ``src/data_prep.py`` (auto-running data prep if cached parquet files are absent).
2. Carve a *time-ordered* calibration slice out of the newest portion of the
   training set so that ``fit < calibration < test`` strictly holds.
3. Train inside clean scikit-learn ``Pipeline`` objects:
   - **Logistic Regression** baseline (``class_weight="balanced"``)
   - **LightGBM** classifier (raw probabilities)
4. Calibrate the fitted LightGBM pipeline via ``CalibratedClassifierCV``
   (``isotonic`` or ``sigmoid``) on the held-out temporal calibration slice.
5. Evaluate and print a comparison table for Logistic Regression, Raw LightGBM
   and Calibrated LightGBM: ROC-AUC, PR-AUC, F1-Score, Log-Loss and Brier Score
   (plus ECE and calibration-tuned threshold diagnostics).
6. Save evaluation plots (``results/roc_pr_curves.png`` and
   ``results/calibration_curve.png``), comparison table
   (``results/model_comparison.csv``), test predictions
   (``results/test_predictions.parquet``) and fitted artifacts under ``models/``.

Usage
-----
    python -m src.train_evaluate
    python -m src.train_evaluate --cal-method sigmoid
    python -m src.train_evaluate --cal-size 0.20 --n-estimators 400 --seed 42

Programmatic
------------
    from src.train_evaluate import train_and_evaluate
    comparison_df, artifacts = train_and_evaluate()
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")  # headless-safe backend before importing pyplot
import matplotlib.pyplot as plt  # noqa: E402

try:
    from sklearn.frozen import FrozenEstimator  # scikit-learn >= 1.6

    _HAS_FROZEN_ESTIMATOR = True
except ImportError:  # pragma: no cover - fallback for older scikit-learn
    FrozenEstimator = None  # type: ignore[assignment]
    _HAS_FROZEN_ESTIMATOR = False

from src.data_prep import (  # noqa: E402
    AUDIT_COLUMNS,
    CATEGORICAL_FEATURES,
    DATE_COL,
    MODEL_FEATURES,
    MODELS_DIR,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
    RESULTS_DIR,
    TARGET,
    assert_no_leakage,
    load_or_prepare_data,
    setup_logging,
    temporal_train_test_split,
)

logger = logging.getLogger("p2p.train_evaluate")

# --------------------------------------------------------------------------- #
# Artifact paths (imported by scoring_fairness.py and app/streamlit_app.py)
# --------------------------------------------------------------------------- #
LOGREG_MODEL_PATH = MODELS_DIR / "logreg_pipeline.joblib"
LGBM_RAW_MODEL_PATH = MODELS_DIR / "lgbm_raw_pipeline.joblib"
LGBM_CAL_MODEL_PATH = MODELS_DIR / "lgbm_calibrated.joblib"
ARTIFACTS_PATH = MODELS_DIR / "training_artifacts.json"

MODEL_COMPARISON_PATH = RESULTS_DIR / "model_comparison.csv"
TEST_PREDS_PATH = RESULTS_DIR / "test_predictions.parquet"
ROC_PR_PLOT_PATH = RESULTS_DIR / "roc_pr_curves.png"
CALIBRATION_PLOT_PATH = RESULTS_DIR / "calibration_curve.png"

_PLOT_STYLES = [
    {"color": "#3b6ea5", "linestyle": "-", "linewidth": 2.0, "marker": "o"},
    {"color": "#d95f02", "linestyle": "-", "linewidth": 2.1, "marker": "s"},
    {"color": "#1b9e77", "linestyle": "--", "linewidth": 2.2, "marker": "^"},
]


def _rel(path: Path) -> str:
    """Format a path relative to the project root when possible."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _check_binary_target(y: np.ndarray, split_name: str) -> None:
    """Ensure both classes (0 and 1) are present in a split."""
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError(
            f"Split '{split_name}' contains only one class ({classes.tolist()}); "
            "cannot train or evaluate binary classifiers."
        )


# --------------------------------------------------------------------------- #
# Pipeline builders
# --------------------------------------------------------------------------- #
def _build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Build a leakage-safe preprocessing ColumnTransformer for origination features."""
    num_steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_logreg_pipeline(
    seed: int = 42,
    c_reg: float = 1.0,
    max_iter: int = 1000,
) -> Pipeline:
    """Logistic Regression baseline with balanced class weights."""
    return Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor(scale_numeric=True)),
            (
                "classifier",
                LogisticRegression(
                    C=c_reg,
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=max_iter,
                    random_state=seed,
                ),
            ),
        ]
    )


def build_lgbm_pipeline(
    seed: int = 42,
    n_estimators: int = 400,
    learning_rate: float = 0.03,
    num_leaves: int = 31,
    min_child_samples: int = 50,
) -> Pipeline:
    """Regularized LightGBM binary classifier inside a scikit-learn Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor(scale_numeric=False)),
            (
                "classifier",
                LGBMClassifier(
                    objective="binary",
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    num_leaves=num_leaves,
                    min_child_samples=min_child_samples,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    random_state=seed,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
    )


def calibrate_pipeline(
    fitted_pipe: Pipeline,
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
    method: str = "isotonic",
) -> CalibratedClassifierCV:
    """
    Fit a post-hoc probability calibrator on a pre-fitted pipeline using a held-out
    time-ordered calibration slice (no refitting of the base estimator).
    """
    if method not in {"isotonic", "sigmoid"}:
        raise ValueError(f"Unsupported calibration method '{method}'; choose 'isotonic' or 'sigmoid'.")
    if method == "isotonic" and len(y_cal) < 1000:
        logger.warning(
            "Calibration slice has only %d rows; isotonic regression may overfit "
            "(consider --cal-method sigmoid).",
            len(y_cal),
        )

    if _HAS_FROZEN_ESTIMATOR:
        calibrator = CalibratedClassifierCV(
            estimator=FrozenEstimator(fitted_pipe),
            method=method,
        )
    else:  # pragma: no cover - scikit-learn < 1.6 compatibility
        calibrator = CalibratedClassifierCV(
            estimator=fitted_pipe,
            method=method,
            cv="prefit",
        )
    calibrator.fit(X_cal, y_cal)
    return calibrator


# --------------------------------------------------------------------------- #
# Metrics & threshold selection
# --------------------------------------------------------------------------- #
def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Weighted average |mean_pred - mean_actual| across equal-frequency bins."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    edges = np.unique(np.quantile(yp, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        return float(abs(yp.mean() - yt.mean()))

    bin_ids = np.digitize(yp, edges[1:-1], right=True)
    n = len(yt)
    ece = 0.0
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        if mask.any():
            ece += (mask.sum() / n) * abs(yp[mask].mean() - yt[mask].mean())
    return float(ece)


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Select the probability cutoff maximizing F1 on a validation/calibration set.

    Matches ``precision_recall_curve`` convention: positive iff ``y_prob >= threshold``.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    p = precision[:-1]
    r = recall[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where((p + r) > 0.0, 2.0 * p * r / (p + r), 0.0)
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx])


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    tuned_threshold: float,
) -> dict:
    """Compute discrimination, thresholded classification and calibration metrics."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=np.float64)

    n_boundary = int(np.sum((yp <= 0.0) | (yp >= 1.0)))
    if n_boundary > 0:
        logger.info(
            "  %s produced %d exact 0/1 boundary probability prediction(s) "
            "(common with isotonic regression at extremes; increases log-loss sensitivity).",
            model_name,
            n_boundary,
        )

    return {
        "Model": model_name,
        "ROC-AUC": float(roc_auc_score(yt, yp)),
        "PR-AUC": float(average_precision_score(yt, yp)),
        "F1-Score (t=0.50)": float(f1_score(yt, (yp >= 0.50).astype(int), zero_division=0)),
        "F1-Score (tuned)": float(f1_score(yt, (yp >= tuned_threshold).astype(int), zero_division=0)),
        "Tuned Threshold": float(tuned_threshold),
        "Log-Loss": float(log_loss(yt, yp)),
        "Brier Score": float(brier_score_loss(yt, yp)),
        "ECE (10-bin)": float(expected_calibration_error(yt, yp, n_bins=10)),
        "Mean Pred PD": float(yp.mean()),
    }


def format_comparison_table(results_df: pd.DataFrame) -> str:
    """Render the model comparison DataFrame as a neatly aligned ASCII table."""
    display = results_df.copy()
    for col in display.columns:
        if col != "Model":
            display[col] = display[col].map(lambda v: f"{v:.4f}")
    return display.to_string(index=False)


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", alpha=0.55)


def plot_roc_pr_curves(
    y_true: np.ndarray,
    probs_by_model: Dict[str, np.ndarray],
    save_path: Path = ROC_PR_PLOT_PATH,
) -> Path:
    """Save side-by-side ROC and Precision-Recall curves to ``save_path``."""
    yt = np.asarray(y_true, dtype=int)
    prevalence = float(yt.mean())

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=150)

    for idx, (name, yp) in enumerate(probs_by_model.items()):
        style = _PLOT_STYLES[idx % len(_PLOT_STYLES)]
        fpr, tpr, _ = roc_curve(yt, yp)
        auc_val = roc_auc_score(yt, yp)
        ax_roc.plot(
            fpr,
            tpr,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            label=f"{name} (AUC = {auc_val:.4f})",
        )

        prec, rec, _ = precision_recall_curve(yt, yp)
        ap_val = average_precision_score(yt, yp)
        ax_pr.plot(
            rec,
            prec,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            label=f"{name} (AP = {ap_val:.4f})",
        )

    ax_roc.plot([0, 1], [0, 1], color="#666666", linestyle=":", linewidth=1.3, label="Random (AUC = 0.5000)")
    ax_roc.set_title("ROC Curve (Temporal Test Set)", fontsize=12, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.set_xlim(-0.01, 1.01)
    ax_roc.set_ylim(-0.01, 1.01)
    ax_roc.legend(loc="lower right", frameon=True, fontsize=8.8)
    _style_axis(ax_roc)

    ax_pr.axhline(
        prevalence,
        color="#666666",
        linestyle=":",
        linewidth=1.3,
        label=f"No-skill baseline (rate = {prevalence:.4f})",
    )
    ax_pr.set_title("Precision-Recall Curve (Temporal Test Set)", fontsize=12, fontweight="bold")
    ax_pr.set_xlabel("Recall (True Positive Rate)")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_xlim(-0.01, 1.01)
    ax_pr.set_ylim(0.0, 1.01)
    ax_pr.legend(loc="upper right", frameon=True, fontsize=8.8)
    _style_axis(ax_pr)

    fig.suptitle(
        "Default Risk Discrimination: Baseline vs. Raw & Calibrated LightGBM",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved ROC & PR curves plot to %s", _rel(save_path))
    return save_path


def plot_calibration_curve(
    y_true: np.ndarray,
    probs_by_model: Dict[str, np.ndarray],
    save_path: Path = CALIBRATION_PLOT_PATH,
    n_bins: int = 10,
) -> Path:
    """Save reliability diagram (left) and predicted PD distributions (right)."""
    yt = np.asarray(y_true, dtype=int)
    prevalence = float(yt.mean())

    fig, (ax_cal, ax_hist) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=150)

    ax_cal.plot([0, 1], [0, 1], color="#444444", linestyle=":", linewidth=1.4, label="Perfectly calibrated")

    bins_hist = np.linspace(0.0, 1.0, 31)
    for idx, (name, yp) in enumerate(probs_by_model.items()):
        style = _PLOT_STYLES[idx % len(_PLOT_STYLES)]
        frac_pos, mean_pred = calibration_curve(yt, yp, n_bins=n_bins, strategy="quantile")
        brier = brier_score_loss(yt, yp)
        ece = expected_calibration_error(yt, yp, n_bins=n_bins)

        ax_cal.plot(
            mean_pred,
            frac_pos,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            marker=style["marker"],
            markersize=5.5,
            label=f"{name}\n  (Brier={brier:.4f}, ECE={ece:.4f})",
        )

        ax_hist.hist(
            yp,
            bins=bins_hist,
            density=True,
            histtype="stepfilled",
            alpha=0.22,
            color=style["color"],
        )
        ax_hist.hist(
            yp,
            bins=bins_hist,
            density=True,
            histtype="step",
            linewidth=1.8,
            linestyle=style["linestyle"],
            color=style["color"],
            label=f"{name} (mean={yp.mean():.3f})",
        )

    ax_cal.set_title(f"Reliability Diagram ({n_bins} Quantile Bins)", fontsize=12, fontweight="bold")
    ax_cal.set_xlabel("Mean Predicted Default Probability")
    ax_cal.set_ylabel("Observed Default Rate")
    ax_cal.set_xlim(-0.02, 1.02)
    ax_cal.set_ylim(-0.02, 1.02)
    ax_cal.legend(loc="upper left", frameon=True, fontsize=8.3)
    _style_axis(ax_cal)

    ax_hist.axvline(
        prevalence,
        color="#222222",
        linestyle="--",
        linewidth=1.5,
        label=f"Actual default rate ({prevalence:.3f})",
    )
    ax_hist.set_title("Predicted Probability Distribution", fontsize=12, fontweight="bold")
    ax_hist.set_xlabel("Predicted Default Probability")
    ax_hist.set_ylabel("Density")
    ax_hist.set_xlim(0.0, 1.0)
    ax_hist.legend(loc="upper right", frameon=True, fontsize=8.3)
    _style_axis(ax_hist)

    fig.suptitle(
        "Probability Calibration Audit (Temporal Test Set)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved calibration curve plot to %s", _rel(save_path))
    return save_path


# --------------------------------------------------------------------------- #
# Training artifact extraction (consumed by app/streamlit_app.py)
# --------------------------------------------------------------------------- #
def _safe_float(value: float, fallback: float = 0.0) -> float:
    return float(value) if pd.notna(value) and np.isfinite(value) else fallback


def _compute_feature_defaults(fit_df: pd.DataFrame) -> dict:
    """Compute fit-set medians, quantiles, modes and category options for scoring."""
    numeric_defaults: Dict[str, float] = {}
    numeric_quantiles: Dict[str, Dict[str, float]] = {}
    for col in NUMERIC_FEATURES:
        series = pd.to_numeric(fit_df[col], errors="coerce").dropna()
        if series.empty:
            numeric_defaults[col] = 0.0
            numeric_quantiles[col] = {"p05": 0.0, "p50": 0.0, "p95": 0.0}
        else:
            q05, q50, q95 = series.quantile([0.05, 0.50, 0.95]).tolist()
            med = _safe_float(q50)
            numeric_defaults[col] = round(med, 4)
            numeric_quantiles[col] = {
                "p05": round(_safe_float(q05), 4),
                "p50": round(med, 4),
                "p95": round(_safe_float(q95), 4),
            }

    categorical_defaults: Dict[str, str] = {}
    categorical_options: Dict[str, List[str]] = {}
    for col in CATEGORICAL_FEATURES:
        vc = fit_df[col].dropna().astype(str).value_counts()
        if vc.empty:
            categorical_defaults[col] = "other"
            categorical_options[col] = ["other"]
        else:
            options = vc.index.tolist()
            categorical_defaults[col] = options[0]
            categorical_options[col] = options

    return {
        "numeric_defaults": numeric_defaults,
        "numeric_quantiles": numeric_quantiles,
        "categorical_defaults": categorical_defaults,
        "categorical_options": categorical_options,
    }


def _extract_lgbm_feature_importance(lgbm_pipe: Pipeline, top_k: int = 15) -> List[dict]:
    """Return top-k transformed features ranked by LightGBM split gain."""
    preprocessor = lgbm_pipe.named_steps["preprocessor"]
    clf = lgbm_pipe.named_steps["classifier"]
    names = preprocessor.get_feature_names_out().tolist()
    gains = clf.booster_.feature_importance(importance_type="gain").astype(float)
    total = float(gains.sum())
    order = np.argsort(gains)[::-1][:top_k]
    return [
        {
            "feature": str(names[i]),
            "gain": round(float(gains[i]), 2),
            "gain_share": round(float(gains[i] / total), 5) if total > 0 else 0.0,
        }
        for i in order
    ]


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def train_and_evaluate(
    cal_method: str = "isotonic",
    cal_size: float = 0.20,
    embargo_months: int = 0,
    seed: int = 42,
    n_estimators: int = 400,
    learning_rate: float = 0.03,
    num_leaves: int = 31,
    min_child_samples: int = 50,
    force_prep: bool = False,
    data_source: str = "auto",
    save: bool = True,
) -> Tuple[pd.DataFrame, dict]:
    """
    Run the full training, calibration, evaluation and plotting pipeline.

    Returns ``(comparison_df, training_artifacts)``.
    """
    overlap_audit = set(AUDIT_COLUMNS).intersection(MODEL_FEATURES)
    if overlap_audit:
        raise AssertionError(f"Audit-only column(s) found inside MODEL_FEATURES: {overlap_audit}")

    train_df, test_df, data_meta = load_or_prepare_data(force=force_prep, source=data_source)
    assert_no_leakage(train_df)
    assert_no_leakage(test_df)

    # ---- Time-ordered calibration split inside training data -------------- #
    fit_df, cal_df, cal_cutoff = temporal_train_test_split(
        train_df,
        test_size=cal_size,
        embargo_months=embargo_months,
    )
    assert fit_df[DATE_COL].max() < cal_df[DATE_COL].min(), "Temporal leakage: fit/cal overlap"
    assert cal_df[DATE_COL].max() < test_df[DATE_COL].min(), "Temporal leakage: cal/test overlap"

    logger.info(
        "TEMPORAL SPLITS | cal_cutoff=%s | embargo=%d month(s)",
        cal_cutoff.date(),
        embargo_months,
    )
    logger.info(
        "  FIT  : %s loans | %s -> %s | default rate %.2f%%",
        f"{len(fit_df):,}",
        fit_df[DATE_COL].min().date(),
        fit_df[DATE_COL].max().date(),
        100 * fit_df[TARGET].mean(),
    )
    logger.info(
        "  CAL  : %s loans | %s -> %s | default rate %.2f%%",
        f"{len(cal_df):,}",
        cal_df[DATE_COL].min().date(),
        cal_df[DATE_COL].max().date(),
        100 * cal_df[TARGET].mean(),
    )
    logger.info(
        "  TEST : %s loans | %s -> %s | default rate %.2f%%",
        f"{len(test_df):,}",
        test_df[DATE_COL].min().date(),
        test_df[DATE_COL].max().date(),
        100 * test_df[TARGET].mean(),
    )

    X_fit, y_fit = fit_df[MODEL_FEATURES], fit_df[TARGET].astype(int).to_numpy()
    X_cal, y_cal = cal_df[MODEL_FEATURES], cal_df[TARGET].astype(int).to_numpy()
    X_test, y_test = test_df[MODEL_FEATURES], test_df[TARGET].astype(int).to_numpy()

    _check_binary_target(y_fit, "fit")
    _check_binary_target(y_cal, "calibration")
    _check_binary_target(y_test, "test")

    # ---- 1. Logistic Regression baseline (class_weight='balanced') -------- #
    t0 = time.perf_counter()
    logger.info("Training Logistic Regression baseline (class_weight='balanced')...")
    logreg_pipe = build_logreg_pipeline(seed=seed)
    logreg_pipe.fit(X_fit, y_fit)
    logger.info("  Logistic Regression trained in %.2fs", time.perf_counter() - t0)

    # ---- 2. Raw LightGBM classifier --------------------------------------- #
    t0 = time.perf_counter()
    logger.info(
        "Training LightGBM classifier (n_estimators=%d, lr=%.3f, num_leaves=%d)...",
        n_estimators,
        learning_rate,
        num_leaves,
    )
    lgbm_pipe = build_lgbm_pipeline(
        seed=seed,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
    )
    lgbm_pipe.fit(X_fit, y_fit)
    logger.info("  LightGBM trained in %.2fs", time.perf_counter() - t0)

    # ---- 3. Probability calibration of LightGBM --------------------------- #
    t0 = time.perf_counter()
    logger.info(
        "Calibrating LightGBM via CalibratedClassifierCV (method='%s', frozen=%s)...",
        cal_method,
        _HAS_FROZEN_ESTIMATOR,
    )
    lgbm_cal = calibrate_pipeline(lgbm_pipe, X_cal, y_cal, method=cal_method)
    logger.info("  Calibration fitted in %.2fs on %s loans", time.perf_counter() - t0, f"{len(y_cal):,}")

    # ---- Predictions & threshold tuning (strictly on calibration slice) --- #
    cal_prob_logreg = logreg_pipe.predict_proba(X_cal)[:, 1]
    cal_prob_lgbm_raw = lgbm_pipe.predict_proba(X_cal)[:, 1]
    cal_prob_lgbm_cal = lgbm_cal.predict_proba(X_cal)[:, 1]

    thr_logreg = find_best_f1_threshold(y_cal, cal_prob_logreg)
    thr_lgbm_raw = find_best_f1_threshold(y_cal, cal_prob_lgbm_raw)
    thr_lgbm_cal = find_best_f1_threshold(y_cal, cal_prob_lgbm_cal)

    test_prob_logreg = np.clip(logreg_pipe.predict_proba(X_test)[:, 1], 0.0, 1.0)
    test_prob_lgbm_raw = np.clip(lgbm_pipe.predict_proba(X_test)[:, 1], 0.0, 1.0)
    test_prob_lgbm_cal = np.clip(lgbm_cal.predict_proba(X_test)[:, 1], 0.0, 1.0)

    label_logreg = "Logistic Regression (balanced)"
    label_lgbm_raw = "Raw LightGBM"
    label_lgbm_cal = f"Calibrated LightGBM ({cal_method})"

    probs_test = {
        label_logreg: test_prob_logreg,
        label_lgbm_raw: test_prob_lgbm_raw,
        label_lgbm_cal: test_prob_lgbm_cal,
    }

    rows = [
        evaluate_predictions(label_logreg, y_test, test_prob_logreg, thr_logreg),
        evaluate_predictions(label_lgbm_raw, y_test, test_prob_lgbm_raw, thr_lgbm_raw),
        evaluate_predictions(label_lgbm_cal, y_test, test_prob_lgbm_cal, thr_lgbm_cal),
    ]
    comparison_df = pd.DataFrame(rows)

    top_features = _extract_lgbm_feature_importance(lgbm_pipe, top_k=15)
    logger.info(
        "Top 8 LightGBM features (gain share): %s",
        ", ".join(f"{f['feature']} ({100 * f['gain_share']:.1f}%)" for f in top_features[:8]),
    )

    test_rate = float(y_test.mean())
    naive_brier = test_rate * (1.0 - test_rate)
    defaults = _compute_feature_defaults(fit_df)
    transformed_names = lgbm_pipe.named_steps["preprocessor"].get_feature_names_out().tolist()

    artifacts = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {
            "scikit_learn": sklearn.__version__,
            "lightgbm": lgb.__version__,
        },
        "data_mode": data_meta.get("data_mode", "unknown"),
        "source_file": data_meta.get("source_file", "unknown"),
        "source_url": data_meta.get("source_url"),
        "provenance_note": data_meta.get("provenance_note", "Dataset provenance not recorded."),
        "unavailable_model_features": data_meta.get("unavailable_model_features", []),
        "available_audit_columns": data_meta.get("available_audit_columns", []),
        "unavailable_audit_columns": data_meta.get("unavailable_audit_columns", []),
        "seed": int(seed),
        "calibration": {
            "method": cal_method,
            "cal_size_requested": float(cal_size),
            "embargo_months": int(embargo_months),
            "cal_cutoff_date": str(cal_cutoff.date()),
            "used_frozen_estimator": _HAS_FROZEN_ESTIMATOR,
        },
        "lgbm_params": {
            "n_estimators": int(n_estimators),
            "learning_rate": float(learning_rate),
            "num_leaves": int(num_leaves),
            "min_child_samples": int(min_child_samples),
        },
        "splits": {
            "n_fit": int(len(fit_df)),
            "n_cal": int(len(cal_df)),
            "n_test": int(len(test_df)),
            "fit_default_rate": round(float(y_fit.mean()), 5),
            "cal_default_rate": round(float(y_cal.mean()), 5),
            "test_default_rate": round(test_rate, 5),
            "naive_test_brier": round(naive_brier, 5),
            "fit_date_range": [str(fit_df[DATE_COL].min().date()), str(fit_df[DATE_COL].max().date())],
            "cal_date_range": [str(cal_df[DATE_COL].min().date()), str(cal_df[DATE_COL].max().date())],
            "test_date_range": [str(test_df[DATE_COL].min().date()), str(test_df[DATE_COL].max().date())],
        },
        "optimal_thresholds": {
            "logreg": round(thr_logreg, 5),
            "lgbm_raw": round(thr_lgbm_raw, 5),
            "lgbm_cal": round(thr_lgbm_cal, 5),
        },
        "feature_names_raw": MODEL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "audit_columns": AUDIT_COLUMNS,
        "feature_names_transformed": transformed_names,
        "top_lgbm_features": top_features,
        **defaults,
        "metrics": rows,
    }

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        joblib.dump(logreg_pipe, LOGREG_MODEL_PATH)
        joblib.dump(lgbm_pipe, LGBM_RAW_MODEL_PATH)
        joblib.dump(lgbm_cal, LGBM_CAL_MODEL_PATH)
        ARTIFACTS_PATH.write_text(json.dumps(artifacts, indent=2), encoding="utf-8")

        comparison_df.to_csv(MODEL_COMPARISON_PATH, index=False)

        base_cols = [
            DATE_COL,
            "loan_amnt",
            "term_months",
            "int_rate",
            "annual_inc",
            "dti",
            "fico_avg",
            "purpose",
            "home_ownership",
            "verification_status",
            *AUDIT_COLUMNS,
            TARGET,
        ]
        pred_cols = list(dict.fromkeys(c for c in base_cols if c in test_df.columns))
        preds_df = test_df[pred_cols].copy()
        unavailable_features = set(data_meta.get("unavailable_model_features", []))
        if "addr_state" not in data_meta.get("available_audit_columns", []):
            preds_df["addr_state"] = "Unavailable"
        if "home_ownership" in unavailable_features:
            preds_df["home_ownership"] = "Unavailable"
        preds_df["prob_logreg"] = test_prob_logreg.astype(np.float32)
        preds_df["prob_lgbm_raw"] = test_prob_lgbm_raw.astype(np.float32)
        preds_df["prob_lgbm_cal"] = test_prob_lgbm_cal.astype(np.float32)
        preds_df.to_parquet(TEST_PREDS_PATH, index=False)

        plot_roc_pr_curves(y_test, probs_test, save_path=ROC_PR_PLOT_PATH)
        plot_calibration_curve(y_test, probs_test, save_path=CALIBRATION_PLOT_PATH)

        logger.info(
            "Saved models & artifacts: %s | %s | %s | %s",
            _rel(LOGREG_MODEL_PATH),
            _rel(LGBM_RAW_MODEL_PATH),
            _rel(LGBM_CAL_MODEL_PATH),
            _rel(ARTIFACTS_PATH),
        )
        logger.info(
            "Saved evaluation outputs: %s | %s",
            _rel(MODEL_COMPARISON_PATH),
            _rel(TEST_PREDS_PATH),
        )

    return comparison_df, artifacts


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train, calibrate and evaluate Logistic Regression and LightGBM credit models."
    )
    p.add_argument(
        "--cal-method",
        choices=["isotonic", "sigmoid"],
        default="isotonic",
        help="Calibration method for CalibratedClassifierCV (default: isotonic).",
    )
    p.add_argument(
        "--cal-size",
        type=float,
        default=0.20,
        help="Fraction of newest training loans held out for calibration (default: 0.20).",
    )
    p.add_argument(
        "--embargo-months",
        type=int,
        default=0,
        help="Optional gap in months between fit and calibration slices (default: 0).",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p.add_argument("--n-estimators", type=int, default=400, help="LightGBM boosting rounds (default: 400).")
    p.add_argument("--learning-rate", type=float, default=0.03, help="LightGBM learning rate (default: 0.03).")
    p.add_argument("--num-leaves", type=int, default=31, help="LightGBM max leaves per tree (default: 31).")
    p.add_argument(
        "--min-child-samples",
        type=int,
        default=50,
        help="LightGBM minimum samples per leaf (default: 50).",
    )
    p.add_argument(
        "--force-prep",
        action="store_true",
        help="Re-run data preparation instead of reusing cached parquet splits.",
    )
    p.add_argument(
        "--data-source",
        choices=["auto", "csv", "synthetic"],
        default="auto",
        help="Data source if preparation runs (default: auto).",
    )
    p.add_argument("--quiet", action="store_true", help="Only log warnings and errors.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv)
    setup_logging(logging.WARNING if args.quiet else logging.INFO)

    comparison_df, artifacts = train_and_evaluate(
        cal_method=args.cal_method,
        cal_size=args.cal_size,
        embargo_months=args.embargo_months,
        seed=args.seed,
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        min_child_samples=args.min_child_samples,
        force_prep=args.force_prep,
        data_source=args.data_source,
    )

    s = artifacts["splits"]
    cal_m = artifacts["calibration"]["method"]
    alt_m = "sigmoid" if cal_m == "isotonic" else "isotonic"

    print("\n" + "=" * 108)
    print("MODEL COMPARISON - TEMPORAL TEST SET")
    print("=" * 108)
    print(
        f"Data mode: {artifacts['data_mode']} ({artifacts['source_file']}) | "
        f"Test loans: {s['n_test']:,} ({s['test_date_range'][0]} -> {s['test_date_range'][1]}) | "
        f"Actual default rate: {s['test_default_rate']:.4f} | "
        f"Naive Brier: {s['naive_test_brier']:.4f}"
    )
    print("-" * 108)
    print(format_comparison_table(comparison_df))
    print("-" * 108)
    print(
        "Notes: 'Tuned Threshold' maximizes F1 on the temporal calibration slice (zero test peeking).\n"
        "       Balanced Logistic Regression shifts probabilities toward 0.50 (higher Log-Loss/Brier).\n"
        f"       Tip: run with '--cal-method {alt_m}' to compare against {cal_m} calibration."
    )
    print(
        f"Plots: {_rel(ROC_PR_PLOT_PATH)} | {_rel(CALIBRATION_PLOT_PATH)}\n"
        f"Table: {_rel(MODEL_COMPARISON_PATH)}"
    )
    print("=" * 108)


if __name__ == "__main__":
    main()
