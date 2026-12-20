"""
scoring_fairness.py
===================
Credit-risk score bands and fairness / disparate-impact audit for the
"Peer-to-Peer Lending Default Risk & Credit Scoring Pipeline".

Inputs (written by ``src/train_evaluate.py``)
---------------------------------------------
- ``results/test_predictions.parquet`` with the columns:
    issue_d, loan_amnt, term_months, int_rate, annual_inc, dti, fico_avg, purpose,
    home_ownership, verification_status, addr_state, default,
    prob_logreg, prob_lgbm_raw, prob_lgbm_cal
- ``models/training_artifacts.json`` (optional, used only for reporting)

Responsibilities
----------------
1. Convert calibrated default probabilities (``prob_lgbm_cal``) into 5 interpretable
   Credit Risk Bands (A: Very Low Risk 0-5% ... E: Very High Risk >35%) and build a
   validation table: count, mean predicted PD and actual observed default rate per band
   (with Wilson 95% intervals and a monotonicity check).
2. Turn the bands into a lending decision (default: decline when PD >= 25%, i.e. bands
   D and E) and audit it across ``home_ownership`` and ``addr_state``:
   approval rate, False Positive Rate (good borrowers wrongly declined),
   False Negative Rate, disparate-impact ratio (four-fifths rule), FPR ratio and
   per-group calibration gap.
3. Save tables and plots:
    results/score_bands_validation.csv
    results/fairness_metrics.csv
    results/score_bands_fairness.png
    models/risk_bands.json   (band definitions, reused by the Streamlit app)

Usage
-----
    python -m src.scoring_fairness
    python -m src.scoring_fairness --approval-threshold 0.25 --min-group-size 150
    python -m src.scoring_fairness --prob-col prob_lgbm_raw

Programmatic
------------
    from src.scoring_fairness import run_scoring_fairness, band_for_probability
    out = run_scoring_fairness()
    band, label = band_for_probability(0.18)      # ("C", "Medium Risk")
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # headless-safe backend before importing pyplot
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.data_prep import MODELS_DIR, PROJECT_ROOT, RESULTS_DIR, TARGET, setup_logging  # noqa: E402
from src.train_evaluate import ARTIFACTS_PATH, TEST_PREDS_PATH  # noqa: E402

logger = logging.getLogger("p2p.scoring_fairness")

# --------------------------------------------------------------------------- #
# Output paths
# --------------------------------------------------------------------------- #
BAND_VALIDATION_PATH = RESULTS_DIR / "score_bands_validation.csv"
FAIRNESS_METRICS_PATH = RESULTS_DIR / "fairness_metrics.csv"
FAIRNESS_PLOT_PATH = RESULTS_DIR / "score_bands_fairness.png"
RISK_BANDS_JSON_PATH = MODELS_DIR / "risk_bands.json"

# --------------------------------------------------------------------------- #
# Risk-band definition (single source of truth; reused by the dashboard)
# --------------------------------------------------------------------------- #
PROB_COL = "prob_lgbm_cal"
PROB_COL_CHOICES = ["prob_lgbm_cal", "prob_lgbm_raw", "prob_logreg"]

# Band k covers  edges[k] <= PD < edges[k+1];  the last band is open-ended (>35%).
BAND_EDGES: List[float] = [0.0, 0.05, 0.15, 0.25, 0.35, 1.0]
BAND_NAMES: List[str] = ["A", "B", "C", "D", "E"]
BAND_LABELS: Dict[str, str] = {
    "A": "Very Low Risk",
    "B": "Low Risk",
    "C": "Medium Risk",
    "D": "High Risk",
    "E": "Very High Risk",
}
BAND_COLORS: List[str] = ["#2e7d32", "#9ccc65", "#fbc02d", "#fb8c00", "#c62828"]

DEFAULT_APPROVAL_THRESHOLD = 0.25  # decline when PD >= 25% -> approve bands A-C, decline D-E
SENSITIVE_ATTRIBUTES: List[str] = ["home_ownership", "addr_state"]

_COLOR_OK = "#3b6ea5"
_COLOR_FLAG = "#c0392b"
_COLOR_SMALL = "#b5b5b5"


def _rel(path: Path) -> str:
    """Format a path relative to the project root when possible."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------- #
# Band assignment
# --------------------------------------------------------------------------- #
def band_range_text(i: int, edges: Sequence[float] = BAND_EDGES) -> str:
    """Human-readable PD range of band ``i`` (e.g. '5%-15%' or '>35%')."""
    lo, hi = edges[i], edges[i + 1]
    if i == len(edges) - 2:
        return f">{lo * 100:.0f}%"
    return f"{lo * 100:.0f}%-{hi * 100:.0f}%"


def assign_band_index(prob, edges: Sequence[float] = BAND_EDGES) -> np.ndarray:
    """Map probabilities to 0-based band indices (A=0 ... E=4)."""
    p = np.asarray(prob, dtype="float64")
    if np.isnan(p).any():
        raise ValueError("Cannot assign risk bands to NaN probabilities.")
    return np.digitize(p, np.asarray(edges[1:-1], dtype="float64"), right=False)


def assign_risk_band(
    prob,
    edges: Sequence[float] = BAND_EDGES,
    names: Sequence[str] = BAND_NAMES,
) -> pd.Categorical:
    """Map probabilities to an ordered categorical of band letters."""
    idx = assign_band_index(prob, edges)
    return pd.Categorical.from_codes(idx, categories=list(names), ordered=True)


def band_for_probability(prob: float) -> Tuple[str, str]:
    """Return ``(band_letter, band_label)`` for a single default probability."""
    idx = int(assign_band_index(np.array([float(prob)]))[0])
    name = BAND_NAMES[idx]
    return name, BAND_LABELS[name]


# --------------------------------------------------------------------------- #
# Statistics helpers
# --------------------------------------------------------------------------- #
def wilson_interval(k, n, z: float = 1.96) -> Tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for binomial proportions (vectorised; NaN where n == 0)."""
    k = np.asarray(k, dtype="float64")
    n = np.asarray(n, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        denom = 1.0 + z**2 / n
        centre = (p + z**2 / (2.0 * n)) / denom
        half = z * np.sqrt(p * (1.0 - p) / n + z**2 / (4.0 * n**2)) / denom
    return np.clip(centre - half, 0.0, 1.0), np.clip(centre + half, 0.0, 1.0)


def _safe_div(a, b):
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / b, np.nan)


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_predictions(prob_col: str = PROB_COL, path: Path = TEST_PREDS_PATH) -> pd.DataFrame:
    """Load ``results/test_predictions.parquet`` written by ``train_evaluate.py``."""
    if not path.exists():
        raise FileNotFoundError(
            f"{_rel(path)} not found. Run `python -m src.train_evaluate` first."
        )
    df = pd.read_parquet(path)
    required = [prob_col, TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{_rel(path)} is missing required column(s): {missing}. "
            "Re-run `python -m src.train_evaluate`."
        )

    n0 = len(df)
    df = df.dropna(subset=[prob_col, TARGET]).copy()
    if len(df) < n0:
        logger.warning("Dropped %d row(s) with missing probability/target.", n0 - len(df))
    df[prob_col] = df[prob_col].astype("float64").clip(0.0, 1.0)
    df[TARGET] = df[TARGET].astype(int)
    for col in SENSITIVE_ATTRIBUTES:
        if col not in df.columns:
            df[col] = "Unavailable"
        else:
            df[col] = df[col].fillna("UNK").astype(str)
    if df[TARGET].nunique() < 2:
        raise ValueError("Test predictions contain a single class; cannot validate bands.")
    return df.reset_index(drop=True)


def _unavailable_group_metrics(
    df: pd.DataFrame, attr: str, prob_col: str, declined: np.ndarray
) -> Tuple[pd.DataFrame, dict]:
    """Represent an absent audit attribute without treating a placeholder as a group."""
    y = df[TARGET].to_numpy(dtype=int)
    p = df[prob_col].to_numpy(dtype="float64")
    declined = np.asarray(declined, dtype=bool)
    n = len(y)
    n_defaults = int(y.sum())
    n_good = n - n_defaults
    fp = int(np.sum(declined & (y == 0)))
    bad_approved = int(np.sum((~declined) & (y == 1)))
    overall = {
        "n": n,
        "default_rate": n_defaults / n if n else np.nan,
        "mean_pred_pd": float(p.mean()) if n else np.nan,
        "approval_rate": 1.0 - float(declined.mean()) if n else np.nan,
        "fpr": fp / n_good if n_good else np.nan,
        "fnr": bad_approved / n_defaults if n_defaults else np.nan,
    }
    row = {
        "attribute": attr,
        "group": "Unavailable",
        "n": 0,
        "n_defaults": 0,
        "observed_default_rate": np.nan,
        "mean_pred_pd": np.nan,
        "calibration_gap": np.nan,
        "decline_rate": np.nan,
        "approval_rate": np.nan,
        "fpr": np.nan,
        "fpr_ci_low": np.nan,
        "fpr_ci_high": np.nan,
        "fnr": np.nan,
        "reference_group": "",
        "di_ratio": np.nan,
        "fpr_ratio": np.nan,
        "fpr_diff": np.nan,
        "eligible": False,
        "flag_di": False,
        "flag_fpr": False,
        "assessment": "Unavailable: field absent from source",
        "n_good": 0,
        "n_declined": 0,
        "n_fp": 0,
        "n_bad_approved": 0,
        "availability": "unavailable",
    }
    return pd.DataFrame([row]), {
        "overall": overall,
        "reference_group": None,
        "reference_approval_rate": np.nan,
        "available": False,
    }


# --------------------------------------------------------------------------- #
# Band validation
# --------------------------------------------------------------------------- #
def build_band_validation(
    y: np.ndarray,
    prob: np.ndarray,
    band_idx: np.ndarray,
    edges: Sequence[float] = BAND_EDGES,
) -> pd.DataFrame:
    """Per-band count, mean predicted PD, observed default rate and 95% Wilson interval."""
    y = np.asarray(y, dtype=int)
    prob = np.asarray(prob, dtype="float64")
    total = len(y)

    rows = []
    for i, name in enumerate(BAND_NAMES):
        m = band_idx == i
        n = int(m.sum())
        k = int(y[m].sum()) if n else 0
        obs = k / n if n else np.nan
        pred = float(prob[m].mean()) if n else np.nan
        lo, hi = wilson_interval(k, n)
        lo, hi = float(lo), float(hi)
        rows.append(
            {
                "Band": name,
                "Risk Label": BAND_LABELS[name],
                "PD Range": band_range_text(i, edges),
                "Loans": n,
                "% of Loans": n / total if total else np.nan,
                "Defaults": k,
                "Mean Predicted PD": pred,
                "Observed Default Rate": obs,
                "Gap (Pred - Obs)": pred - obs if n else np.nan,
                "Obs 95% CI Low": lo,
                "Obs 95% CI High": hi,
                "Pred PD inside Obs CI": bool(lo <= pred <= hi) if n else np.nan,
            }
        )

    k_all = int(y.sum())
    lo, hi = wilson_interval(k_all, total)
    pred_all = float(prob.mean())
    obs_all = k_all / total
    rows.append(
        {
            "Band": "All",
            "Risk Label": "Portfolio",
            "PD Range": "0%-100%",
            "Loans": total,
            "% of Loans": 1.0,
            "Defaults": k_all,
            "Mean Predicted PD": pred_all,
            "Observed Default Rate": obs_all,
            "Gap (Pred - Obs)": pred_all - obs_all,
            "Obs 95% CI Low": float(lo),
            "Obs 95% CI High": float(hi),
            "Pred PD inside Obs CI": bool(lo <= pred_all <= hi),
        }
    )
    return pd.DataFrame(rows)


def check_band_monotonicity(band_df: pd.DataFrame) -> bool:
    """True if observed default rates are non-decreasing from Band A to Band E (non-empty bands)."""
    body = band_df[band_df["Band"].isin(BAND_NAMES) & (band_df["Loans"] > 0)]
    obs = body["Observed Default Rate"].to_numpy(dtype="float64")
    return bool(len(obs) < 2 or np.all(np.diff(obs) >= -1e-12))


def format_band_table(band_df: pd.DataFrame) -> str:
    """Render the band validation table for console output."""
    d = band_df.copy()
    d["Loans"] = d["Loans"].map(lambda v: f"{int(v):,}")
    d["Defaults"] = d["Defaults"].map(lambda v: f"{int(v):,}")
    d["% of Loans"] = d["% of Loans"].map(lambda v: f"{100 * v:.1f}%")
    for c in ["Mean Predicted PD", "Observed Default Rate", "Obs 95% CI Low", "Obs 95% CI High"]:
        d[c] = d[c].map(lambda v: "-" if pd.isna(v) else f"{100 * v:.2f}%")
    d["Gap (Pred - Obs)"] = d["Gap (Pred - Obs)"].map(
        lambda v: "-" if pd.isna(v) else f"{100 * v:+.2f}pp"
    )
    d["Pred PD inside Obs CI"] = d["Pred PD inside Obs CI"].map(
        lambda v: "-" if pd.isna(v) else ("yes" if bool(v) else "NO")
    )
    d = d.rename(columns={"Obs 95% CI Low": "CI Low", "Obs 95% CI High": "CI High",
                          "Pred PD inside Obs CI": "In CI"})
    return d.to_string(index=False)


# --------------------------------------------------------------------------- #
# Fairness / disparate-impact audit
# --------------------------------------------------------------------------- #
def compute_group_metrics(
    df: pd.DataFrame,
    attr: str,
    prob_col: str,
    declined: np.ndarray,
    min_group_size: int = 150,
    min_negatives: int = 100,
    di_threshold: float = 0.80,
    fpr_ratio_threshold: float = 1.25,
    reference: str = "best",
) -> Tuple[pd.DataFrame, dict]:
    """
    Group-level fairness metrics for one attribute.

    Decision: ``declined`` = predicted high risk. Definitions
      approval rate = share of group approved
      FPR           = share of non-defaulters (good borrowers) that were declined
      FNR           = share of defaulters that were approved
      DI ratio      = group approval rate / reference-group approval rate (four-fifths rule: < 0.80 flags)
      FPR ratio     = group FPR / overall FPR (> 1.25 flags a heavier false-decline burden)

    Groups below ``min_group_size`` loans or ``min_negatives`` good borrowers are reported
    but never flagged (estimates are too noisy).
    """
    if reference not in {"best", "largest"}:
        raise ValueError("reference must be 'best' or 'largest'")

    work = pd.DataFrame(
        {
            "group": df[attr].astype(str).to_numpy(),
            "y": df[TARGET].to_numpy(dtype=int),
            "p": df[prob_col].to_numpy(dtype="float64"),
            "declined": np.asarray(declined, dtype=bool),
        }
    )
    work["fp"] = work["declined"] & (work["y"] == 0)
    work["bad_approved"] = (~work["declined"]) & (work["y"] == 1)

    agg = work.groupby("group", observed=True).agg(
        n=("y", "size"),
        n_defaults=("y", "sum"),
        n_declined=("declined", "sum"),
        n_fp=("fp", "sum"),
        n_bad_approved=("bad_approved", "sum"),
        mean_pred_pd=("p", "mean"),
    )
    agg = agg.astype({"n": int, "n_defaults": int, "n_declined": int, "n_fp": int, "n_bad_approved": int})
    agg["n_good"] = agg["n"] - agg["n_defaults"]

    # Overall reference quantities
    n_all = int(len(work))
    n_def_all = int(work["y"].sum())
    n_good_all = n_all - n_def_all
    overall = {
        "n": n_all,
        "default_rate": n_def_all / n_all,
        "mean_pred_pd": float(work["p"].mean()),
        "approval_rate": 1.0 - float(work["declined"].mean()),
        "fpr": float(work["fp"].sum() / n_good_all) if n_good_all else np.nan,
        "fnr": float(work["bad_approved"].sum() / n_def_all) if n_def_all else np.nan,
    }

    tbl = agg.reset_index()
    tbl.insert(0, "attribute", attr)
    tbl["observed_default_rate"] = _safe_div(tbl["n_defaults"], tbl["n"])
    tbl["calibration_gap"] = tbl["mean_pred_pd"] - tbl["observed_default_rate"]
    tbl["decline_rate"] = _safe_div(tbl["n_declined"], tbl["n"])
    tbl["approval_rate"] = 1.0 - tbl["decline_rate"]
    tbl["fpr"] = _safe_div(tbl["n_fp"], tbl["n_good"])
    lo, hi = wilson_interval(tbl["n_fp"], tbl["n_good"])
    tbl["fpr_ci_low"], tbl["fpr_ci_high"] = lo, hi
    tbl["fnr"] = _safe_div(tbl["n_bad_approved"], tbl["n_defaults"])

    tbl["eligible"] = (tbl["n"] >= min_group_size) & (tbl["n_good"] >= min_negatives)

    # Reference group for the disparate-impact ratio
    elig = tbl[tbl["eligible"]]
    if elig.empty:
        ref_group, ref_rate = None, np.nan
        logger.warning(
            "[%s] no group reaches min_group_size=%d / min_negatives=%d; nothing will be flagged.",
            attr, min_group_size, min_negatives,
        )
    else:
        ref_row = elig.loc[elig["approval_rate"].idxmax()] if reference == "best" \
            else elig.loc[elig["n"].idxmax()]
        ref_group, ref_rate = str(ref_row["group"]), float(ref_row["approval_rate"])
        if len(elig) < 2:
            logger.warning("[%s] only one eligible group; disparate-impact ratio is uninformative.", attr)

    tbl["reference_group"] = ref_group if ref_group is not None else ""
    tbl["di_ratio"] = _safe_div(tbl["approval_rate"], np.full(len(tbl), ref_rate))
    tbl["fpr_ratio"] = _safe_div(tbl["fpr"], np.full(len(tbl), overall["fpr"]))
    tbl["fpr_diff"] = tbl["fpr"] - overall["fpr"]

    tbl["flag_di"] = tbl["eligible"] & (tbl["di_ratio"] < di_threshold)
    tbl["flag_fpr"] = tbl["eligible"] & (tbl["fpr_ratio"] > fpr_ratio_threshold)

    def _assess(row) -> str:
        if not row["eligible"]:
            return "n/a (small sample)"
        if row["flag_di"] and row["flag_fpr"]:
            return "REVIEW: approval DI + FPR"
        if row["flag_di"]:
            return "REVIEW: approval DI"
        if row["flag_fpr"]:
            return "REVIEW: FPR"
        return "OK"

    tbl["assessment"] = tbl.apply(_assess, axis=1)
    tbl["availability"] = "available"
    tbl = tbl.sort_values("n", ascending=False).reset_index(drop=True)

    ordered = [
        "attribute", "group", "n", "n_defaults", "observed_default_rate", "mean_pred_pd",
        "calibration_gap", "approval_rate", "decline_rate", "fpr", "fpr_ci_low", "fpr_ci_high",
        "fnr", "di_ratio", "fpr_ratio", "fpr_diff", "eligible", "flag_di", "flag_fpr",
        "assessment", "reference_group", "n_good", "n_declined", "n_fp", "n_bad_approved",
        "availability",
    ]
    info = {
        "overall": overall,
        "reference_group": ref_group,
        "reference_approval_rate": ref_rate,
        "available": True,
    }
    return tbl[ordered], info


def format_fairness_table(tbl: pd.DataFrame, max_rows: Optional[int] = None) -> str:
    """Render a fairness table for console output."""
    d = tbl.head(max_rows) if max_rows else tbl
    out = pd.DataFrame(
        {
            "group": d["group"],
            "n": d["n"].map(lambda v: f"{int(v):,}"),
            "default%": d["observed_default_rate"].map(lambda v: f"{100 * v:.1f}"),
            "meanPD%": d["mean_pred_pd"].map(lambda v: f"{100 * v:.1f}"),
            "approval%": d["approval_rate"].map(lambda v: f"{100 * v:.1f}"),
            "FPR%": d["fpr"].map(lambda v: "-" if pd.isna(v) else f"{100 * v:.1f}"),
            "FPR 95% CI": [
                "-" if pd.isna(a) else f"[{100 * a:.1f}, {100 * b:.1f}]"
                for a, b in zip(d["fpr_ci_low"], d["fpr_ci_high"])
            ],
            "FNR%": d["fnr"].map(lambda v: "-" if pd.isna(v) else f"{100 * v:.1f}"),
            "DI ratio": d["di_ratio"].map(lambda v: "-" if pd.isna(v) else f"{v:.2f}"),
            "FPR ratio": d["fpr_ratio"].map(lambda v: "-" if pd.isna(v) else f"{v:.2f}"),
            "assessment": d["assessment"],
        }
    )
    return out.to_string(index=False)


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax.set_axisbelow(True)


def _flagged_bars(
    ax: plt.Axes,
    tbl: pd.DataFrame,
    value_col: str,
    flag_col: str,
    title: str,
    ylabel: str,
    ci_cols: Optional[Tuple[str, str]] = None,
    hlines: Optional[List[Tuple[float, str, str, str]]] = None,
    annotate: bool = True,
    rotate: int = 0,
    tick_fontsize: float = 9.0,
) -> None:
    """Bar chart per group; red = flagged, blue = eligible/OK, grey = small sample."""
    x = np.arange(len(tbl))
    vals = tbl[value_col].to_numpy(dtype="float64")
    colors = [
        _COLOR_FLAG if f else (_COLOR_OK if e else _COLOR_SMALL)
        for f, e in zip(tbl[flag_col], tbl["eligible"])
    ]
    yerr = None
    if ci_cols is not None:
        lo = tbl[ci_cols[0]].to_numpy(dtype="float64")
        hi = tbl[ci_cols[1]].to_numpy(dtype="float64")
        yerr = np.vstack(
            [np.nan_to_num(np.clip(vals - lo, 0, None)), np.nan_to_num(np.clip(hi - vals, 0, None))]
        )
    ax.bar(x, np.nan_to_num(vals), color=colors, alpha=0.92, yerr=yerr, capsize=3, ecolor="#333333",
           width=0.72)
    if hlines:
        for yv, color, ls, label in hlines:
            if pd.notna(yv):
                ax.axhline(yv, color=color, linestyle=ls, linewidth=1.5, label=label)
        ax.legend(loc="upper right", fontsize=7.8, frameon=True)
    if annotate:
        for xi, v in zip(x, vals):
            if pd.notna(v):
                ax.text(xi, v, f"{100 * v:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(
        tbl["group"].tolist(), rotation=rotate, ha="right" if rotate else "center", fontsize=tick_fontsize
    )
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel)
    ymax = np.nanmax(vals) if np.isfinite(vals).any() else 1.0
    ax.set_ylim(0, min(1.0, max(0.05, ymax * 1.30)))
    _style_axis(ax)


def plot_fairness_dashboard(
    band_df: pd.DataFrame,
    ho_tbl: pd.DataFrame,
    ho_info: dict,
    st_tbl: pd.DataFrame,
    st_info: dict,
    scored: pd.DataFrame,
    approval_threshold: float,
    di_threshold: float,
    fpr_ratio_threshold: float,
    top_states: int = 20,
    save_path: Path = FAIRNESS_PLOT_PATH,
) -> Path:
    """Save the 2x3 score-band validation + fairness dashboard."""
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.5), dpi=150)

    # (0,0) Band validation: observed default rate vs mean predicted PD ------------------
    ax = axes[0, 0]
    body = band_df[band_df["Band"].isin(BAND_NAMES)].reset_index(drop=True)
    x = np.arange(len(body))
    obs = body["Observed Default Rate"].to_numpy(dtype="float64")
    pred = body["Mean Predicted PD"].to_numpy(dtype="float64")
    lo = body["Obs 95% CI Low"].to_numpy(dtype="float64")
    hi = body["Obs 95% CI High"].to_numpy(dtype="float64")
    yerr = np.vstack([np.nan_to_num(np.clip(obs - lo, 0, None)), np.nan_to_num(np.clip(hi - obs, 0, None))])
    ax.bar(x, np.nan_to_num(obs), color=BAND_COLORS, alpha=0.9, yerr=yerr, capsize=3,
           ecolor="#333333", width=0.65, label="Observed default rate (95% CI)")
    ax.scatter(x, pred, marker="D", s=46, color="black", zorder=5, label="Mean predicted PD")
    for xi, (n, o) in enumerate(zip(body["Loans"], obs)):
        top = np.nanmax([o, pred[xi]]) if np.isfinite([o, pred[xi]]).any() else 0.0
        ax.text(xi, (0 if np.isnan(top) else top) + 0.012, f"n={int(n):,}", ha="center", fontsize=8.2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n{BAND_LABELS[n]}\n({body.loc[i, 'PD Range']})"
                        for i, n in enumerate(body["Band"])], fontsize=8.2)
    ax.set_title("Risk-Band Validation (Temporal Test Set)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Default rate")
    ax.set_ylim(0, min(1.0, max(0.10, np.nanmax(np.r_[hi[np.isfinite(hi)], pred[np.isfinite(pred)], 0.05]) * 1.25)))
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)
    _style_axis(ax)

    # (0,1) home_ownership approval rate --------------------------------------------------
    ho_plot = ho_tbl.sort_values("n", ascending=False).reset_index(drop=True)
    ref_ap = ho_info["reference_approval_rate"]
    _flagged_bars(
        axes[0, 1], ho_plot, "approval_rate", "flag_di",
        f"Approval Rate by home_ownership (approve if PD < {approval_threshold:.0%})",
        "Approval rate",
        hlines=[
            (ho_info["overall"]["approval_rate"], "#555555", ":", "Overall approval rate"),
            (di_threshold * ref_ap if pd.notna(ref_ap) else np.nan, _COLOR_FLAG, "--",
             f"{di_threshold:.0%} of reference ({ho_info['reference_group']})"),
        ],
    )
    axes[0, 1].set_ylim(0, 1.15)
    axes[0, 1].legend(
        handles=[
            Patch(color=_COLOR_OK, label="Within four-fifths rule"),
            Patch(color=_COLOR_FLAG, label="Flagged (DI < threshold)"),
            Patch(color=_COLOR_SMALL, label="Small sample (not flagged)"),
            plt.Line2D([0], [0], color="#555555", linestyle=":", label="Overall approval rate"),
            plt.Line2D([0], [0], color=_COLOR_FLAG, linestyle="--",
                       label=f"{di_threshold:.0%} of reference ({ho_info['reference_group']})"),
        ],
        loc="lower right", fontsize=7.6, frameon=True,
    )

    # (0,2) home_ownership FPR with Wilson CI ---------------------------------------------
    ov_fpr = ho_info["overall"]["fpr"]
    _flagged_bars(
        axes[0, 2], ho_plot, "fpr", "flag_fpr",
        "False Positive Rate by home_ownership\n(good borrowers wrongly declined)",
        "FPR (95% Wilson CI)",
        ci_cols=("fpr_ci_low", "fpr_ci_high"),
        hlines=[
            (ov_fpr, "#555555", ":", f"Overall FPR ({ov_fpr:.1%})"),
            (fpr_ratio_threshold * ov_fpr, _COLOR_FLAG, "--", f"{fpr_ratio_threshold:.2f}x overall"),
        ],
    )

    # (1,0) / (1,1) addr_state -----------------------------------------------------------
    st_top = st_tbl.sort_values("n", ascending=False).head(top_states)
    st_ap = st_top.sort_values("approval_rate", ascending=False).reset_index(drop=True)
    ref_ap_s = st_info["reference_approval_rate"]
    _flagged_bars(
        axes[1, 0], st_ap, "approval_rate", "flag_di",
        (
            f"Approval Rate by addr_state (top {len(st_top)} states by volume)"
            if st_info.get("available", True)
            else "State-based fairness unavailable in source data"
        ),
        "Approval rate",
        hlines=[
            (st_info["overall"]["approval_rate"], "#555555", ":", "Overall approval rate"),
            (di_threshold * ref_ap_s if pd.notna(ref_ap_s) else np.nan, _COLOR_FLAG, "--",
             f"{di_threshold:.0%} of reference ({st_info['reference_group']})"),
        ],
        annotate=False, rotate=90, tick_fontsize=8.0,
    )
    axes[1, 0].set_ylim(0, 1.05)

    st_fpr = st_top.sort_values("fpr", ascending=False).reset_index(drop=True)
    ov_fpr_s = st_info["overall"]["fpr"]
    _flagged_bars(
        axes[1, 1], st_fpr, "fpr", "flag_fpr",
        (
            f"False Positive Rate by addr_state (top {len(st_top)} states by volume)"
            if st_info.get("available", True)
            else "State-based FPR unavailable in source data"
        ),
        "FPR (95% Wilson CI)",
        ci_cols=("fpr_ci_low", "fpr_ci_high"),
        hlines=[
            (ov_fpr_s, "#555555", ":", f"Overall FPR ({ov_fpr_s:.1%})"),
            (fpr_ratio_threshold * ov_fpr_s, _COLOR_FLAG, "--", f"{fpr_ratio_threshold:.2f}x overall"),
        ],
        annotate=False, rotate=90, tick_fontsize=8.0,
    )

    # (1,2) band mix by home_ownership ----------------------------------------------------
    ax = axes[1, 2]
    order = ho_plot["group"].tolist()
    mix = pd.crosstab(scored["home_ownership"], scored["band"]).reindex(index=order, columns=BAND_NAMES,
                                                                       fill_value=0)
    share = mix.div(mix.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    bottom = np.zeros(len(share))
    for name, color in zip(BAND_NAMES, BAND_COLORS):
        vals = share[name].to_numpy()
        ax.bar(np.arange(len(share)), vals, bottom=bottom, color=color, width=0.7,
               label=f"Band {name} ({BAND_LABELS[name]})")
        for xi, (v, b) in enumerate(zip(vals, bottom)):
            if v >= 0.06:
                ax.text(xi, b + v / 2, f"{100 * v:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if name in ("A", "E") else "black")
        bottom += vals
    ax.set_xticks(np.arange(len(share)))
    ax.set_xticklabels(share.index.tolist(), fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_title("Risk-Band Mix by home_ownership", fontsize=11, fontweight="bold")
    ax.set_ylabel("Share of group's loans")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=7.6, frameon=False)
    _style_axis(ax)

    fig.suptitle(
        "Credit Risk Bands & Fairness Audit  |  decision: decline if calibrated PD >= "
        f"{approval_threshold:.0%}  |  flags: DI < {di_threshold:.2f} or FPR ratio > {fpr_ratio_threshold:.2f}",
        fontsize=13, fontweight="bold", y=1.0,
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved fairness dashboard to %s", _rel(save_path))
    return save_path


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _read_calibration_method() -> str:
    """Best-effort read of the calibration method from the training artifacts."""
    try:
        art = json.loads(ARTIFACTS_PATH.read_text(encoding="utf-8"))
        return str(art.get("calibration", {}).get("method", "unknown"))
    except (OSError, json.JSONDecodeError):
        return "unknown"


def save_risk_band_definition(approval_threshold: float, prob_col: str,
                              path: Path = RISK_BANDS_JSON_PATH) -> Path:
    """Persist band definitions so that other modules (e.g. the dashboard) stay consistent."""
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "probability_column": prob_col,
        "calibration_method": _read_calibration_method(),
        "edges": BAND_EDGES,
        "bands": [
            {
                "band": n,
                "label": BAND_LABELS[n],
                "pd_lower": BAND_EDGES[i],
                "pd_upper": BAND_EDGES[i + 1],
                "range_text": band_range_text(i),
                "color": BAND_COLORS[i],
            }
            for i, n in enumerate(BAND_NAMES)
        ],
        "approval_threshold": approval_threshold,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def run_scoring_fairness(
    prob_col: str = PROB_COL,
    approval_threshold: float = DEFAULT_APPROVAL_THRESHOLD,
    min_group_size: int = 150,
    min_negatives: int = 100,
    di_threshold: float = 0.80,
    fpr_ratio_threshold: float = 1.25,
    reference: str = "best",
    top_states: int = 20,
    save: bool = True,
) -> dict:
    """Run band validation and the fairness audit. Returns a dict of result tables."""
    if prob_col not in PROB_COL_CHOICES:
        raise ValueError(f"prob_col must be one of {PROB_COL_CHOICES}")
    if not 0.0 < approval_threshold < 1.0:
        raise ValueError("approval_threshold must be in (0, 1)")

    df = load_predictions(prob_col)
    y = df[TARGET].to_numpy(dtype=int)
    p = df[prob_col].to_numpy(dtype="float64")

    # ---- 1. Risk bands + validation table --------------------------------------------
    band_idx = assign_band_index(p)
    df["band"] = pd.Categorical.from_codes(band_idx, categories=BAND_NAMES, ordered=True)
    band_df = build_band_validation(y, p, band_idx)
    monotonic = check_band_monotonicity(band_df)

    empty = band_df[band_df["Band"].isin(BAND_NAMES) & (band_df["Loans"] == 0)]["Band"].tolist()
    if empty:
        logger.warning("Empty risk band(s) on the test set: %s", empty)
    if not monotonic:
        logger.warning("Observed default rates are NOT monotonic across bands A->E.")

    # ---- 2. Decisions + fairness audit -----------------------------------------------
    declined = p >= approval_threshold
    kwargs = dict(
        prob_col=prob_col, declined=declined, min_group_size=min_group_size,
        min_negatives=min_negatives, di_threshold=di_threshold,
        fpr_ratio_threshold=fpr_ratio_threshold, reference=reference,
    )
    if df["home_ownership"].eq("Unavailable").all():
        ho_tbl, ho_info = _unavailable_group_metrics(df, "home_ownership", prob_col, declined)
    else:
        ho_tbl, ho_info = compute_group_metrics(df, "home_ownership", **kwargs)
    if df["addr_state"].eq("Unavailable").all():
        st_tbl, st_info = _unavailable_group_metrics(df, "addr_state", prob_col, declined)
    else:
        st_tbl, st_info = compute_group_metrics(df, "addr_state", **kwargs)
    fairness_df = pd.concat([ho_tbl, st_tbl], ignore_index=True)

    # ---- 3. Persist ------------------------------------------------------------------
    if save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        band_df.to_csv(BAND_VALIDATION_PATH, index=False)
        fairness_df.to_csv(FAIRNESS_METRICS_PATH, index=False)
        save_risk_band_definition(approval_threshold, prob_col)
        plot_fairness_dashboard(
            band_df, ho_tbl, ho_info, st_tbl, st_info, df,
            approval_threshold=approval_threshold, di_threshold=di_threshold,
            fpr_ratio_threshold=fpr_ratio_threshold, top_states=top_states,
        )
        logger.info(
            "Saved: %s | %s | %s",
            _rel(BAND_VALIDATION_PATH), _rel(FAIRNESS_METRICS_PATH), _rel(RISK_BANDS_JSON_PATH),
        )

    return {
        "band_validation": band_df,
        "fairness": fairness_df,
        "home_ownership": ho_tbl,
        "addr_state": st_tbl,
        "home_ownership_info": ho_info,
        "addr_state_info": st_info,
        "monotonic": monotonic,
        "prob_col": prob_col,
        "approval_threshold": approval_threshold,
        "n_test": int(len(df)),
        "thresholds": {
            "di_threshold": di_threshold,
            "fpr_ratio_threshold": fpr_ratio_threshold,
            "min_group_size": min_group_size,
            "min_negatives": min_negatives,
            "reference": reference,
        },
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Credit-risk score bands validation and fairness / disparate-impact audit."
    )
    p.add_argument("--prob-col", choices=PROB_COL_CHOICES, default=PROB_COL,
                   help="Probability column used for banding (default: prob_lgbm_cal).")
    p.add_argument("--approval-threshold", type=float, default=DEFAULT_APPROVAL_THRESHOLD,
                   help="Decline when PD >= threshold (default 0.25 -> bands D and E declined).")
    p.add_argument("--min-group-size", type=int, default=150,
                   help="Minimum loans per group to be eligible for flagging (default: 150).")
    p.add_argument("--min-negatives", type=int, default=100,
                   help="Minimum non-defaulters per group to be eligible for flagging (default: 100).")
    p.add_argument("--di-threshold", type=float, default=0.80,
                   help="Four-fifths rule threshold for the approval-rate ratio (default: 0.80).")
    p.add_argument("--fpr-ratio-threshold", type=float, default=1.25,
                   help="Flag groups whose FPR exceeds this multiple of the overall FPR (default: 1.25).")
    p.add_argument("--reference", choices=["best", "largest"], default="best",
                   help="Reference group for DI: highest approval rate or largest group (default: best).")
    p.add_argument("--top-states", type=int, default=20,
                   help="Number of states (by volume) shown in the plot (default: 20).")
    p.add_argument("--quiet", action="store_true", help="Only log warnings and errors.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv)
    setup_logging(logging.WARNING if args.quiet else logging.INFO)

    res = run_scoring_fairness(
        prob_col=args.prob_col,
        approval_threshold=args.approval_threshold,
        min_group_size=args.min_group_size,
        min_negatives=args.min_negatives,
        di_threshold=args.di_threshold,
        fpr_ratio_threshold=args.fpr_ratio_threshold,
        reference=args.reference,
        top_states=args.top_states,
    )

    th = res["thresholds"]
    ho, st = res["home_ownership"], res["addr_state"]
    ho_info, st_info = res["home_ownership_info"], res["addr_state_info"]
    ov = ho_info["overall"]
    width = 118

    print("\n" + "=" * width)
    print("CREDIT RISK BAND VALIDATION - TEMPORAL TEST SET")
    print("=" * width)
    print(f"Probability: {res['prob_col']} (calibration: {_read_calibration_method()}) | "
          f"Test loans: {res['n_test']:,} | Source: {_rel(TEST_PREDS_PATH)}")
    print("-" * width)
    print(format_band_table(res["band_validation"]))
    print("-" * width)
    print(f"Monotonic observed default rate A->E: {'YES' if res['monotonic'] else 'NO (review)'}")
    print("Note: 'In CI' = mean predicted PD lies inside the 95% Wilson interval of the observed rate.")
    print(f"Saved: {_rel(BAND_VALIDATION_PATH)}")

    print("\n" + "=" * width)
    print("FAIRNESS / DISPARATE-IMPACT AUDIT")
    print("=" * width)
    print(f"Decision rule : decline if PD >= {res['approval_threshold']:.0%} "
          f"| overall approval {ov['approval_rate']:.1%} | overall FPR {ov['fpr']:.1%} "
          f"| overall FNR {ov['fnr']:.1%}")
    print(f"Flags         : approval DI ratio < {th['di_threshold']:.2f} (vs {th['reference']} group) "
          f"or FPR ratio > {th['fpr_ratio_threshold']:.2f} (vs overall) | eligible groups: "
          f">= {th['min_group_size']} loans and >= {th['min_negatives']} non-defaulters")

    print("\n--- home_ownership " + "-" * (width - 19))
    print(f"Reference group (DI): {ho_info['reference_group']} "
          f"(approval {ho_info['reference_approval_rate']:.1%})")
    print(format_fairness_table(ho))

    print("\n--- addr_state (largest 15 groups by volume) " + "-" * (width - 45))
    elig_states = int(st["eligible"].sum())
    print(f"Reference group (DI): {st_info['reference_group']} "
          f"(approval {st_info['reference_approval_rate']:.1%}) | "
          f"eligible states: {elig_states}/{len(st)}")
    print(format_fairness_table(st, max_rows=15))

    flagged_ho = ho[ho["assessment"].str.startswith("REVIEW")]["group"].tolist()
    flagged_st = st[st["assessment"].str.startswith("REVIEW")]["group"].tolist()
    print("\n" + "-" * width)
    print(f"Flagged home_ownership groups: {flagged_ho if flagged_ho else 'none'}")
    print(f"Flagged addr_state groups    : {flagged_st if flagged_st else 'none'}")
    print("-" * width)
    print(
        "Interpretation: approval-rate gaps can legitimately reflect different underlying default risk\n"
        "(compare 'default%' and 'meanPD%'); a high FPR ratio means creditworthy borrowers in that group\n"
        "are declined more often. These are audit diagnostics, not legal compliance findings, and\n"
        "small groups have wide confidence intervals."
    )
    print(f"Saved: {_rel(FAIRNESS_METRICS_PATH)} | {_rel(FAIRNESS_PLOT_PATH)} | {_rel(RISK_BANDS_JSON_PATH)}")
    print("=" * width)


if __name__ == "__main__":
    main()
