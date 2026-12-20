"""
streamlit_app.py
================
Credit-scoring workbench for the
"Peer-to-Peer Lending Default Risk & Credit Scoring Pipeline".

Artifacts consumed (written by the earlier pipeline stages):

  models/lgbm_calibrated.joblib      (src/train_evaluate.py)   calibrated LightGBM -> headline PD
  models/lgbm_raw_pipeline.joblib    (src/train_evaluate.py)   raw LightGBM pipeline -> TreeSHAP drivers
  models/training_artifacts.json     (src/train_evaluate.py)   defaults, quantiles, provenance, metrics
  models/risk_bands.json             (src/scoring_fairness.py) band edges, labels, approval threshold
  results/*.csv, results/*.png       (all stages)              validation tables and figures

Run from the project root:

    python -m src.data_prep
    python -m src.train_evaluate
    python -m src.scoring_fairness
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import html as html_lib
import json
import re
import sys
from pathlib import Path
from string import Template
from typing import Dict, List, Optional, Tuple

# Make `src` importable when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data_prep import (  # noqa: E402
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    add_ratio_features,
    compute_installment,
)
from src.scoring_fairness import (  # noqa: E402
    BAND_COLORS,
    BAND_EDGES,
    BAND_LABELS,
    BAND_NAMES,
    BAND_VALIDATION_PATH,
    DEFAULT_APPROVAL_THRESHOLD,
    FAIRNESS_METRICS_PATH,
    FAIRNESS_PLOT_PATH,
    RISK_BANDS_JSON_PATH,
    band_range_text,
)
from src.train_evaluate import (  # noqa: E402
    ARTIFACTS_PATH,
    CALIBRATION_PLOT_PATH,
    LGBM_CAL_MODEL_PATH,
    LGBM_RAW_MODEL_PATH,
    MODEL_COMPARISON_PATH,
    ROC_PR_PLOT_PATH,
)

EDA_SUMMARY_PATH = PROJECT_ROOT / "results" / "eda_summary.csv"
EDA_OVERVIEW_PATH = PROJECT_ROOT / "results" / "eda_overview.png"
LEAKAGE_AUDIT_PATH = PROJECT_ROOT / "results" / "leakage_audit.txt"

st.set_page_config(
    page_title="P2P Credit Risk Workbench",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Display metadata
# --------------------------------------------------------------------------- #
FEATURE_LABELS: Dict[str, str] = {
    "loan_amnt": "Loan amount",
    "term_months": "Loan term (months)",
    "int_rate": "Interest rate",
    "installment": "Monthly instalment",
    "annual_inc": "Annual income",
    "dti": "Debt-to-income (DTI)",
    "fico_avg": "FICO score",
    "inq_last_6mths": "Credit inquiries (6 mo)",
    "open_acc": "Open credit lines",
    "pub_rec": "Public records",
    "revol_bal": "Revolving balance",
    "revol_util": "Revolving utilisation",
    "total_acc": "Total credit lines",
    "delinq_2yrs": "Delinquencies (2 yrs)",
    "mort_acc": "Mortgage accounts",
    "pub_rec_bankruptcies": "Public-record bankruptcies",
    "emp_length_years": "Employment length (yrs)",
    "credit_history_years": "Credit history (yrs)",
    "loan_to_income": "Loan-to-income ratio",
    "payment_to_income": "Payment-to-income ratio",
    "purpose": "Loan purpose",
    "home_ownership": "Home ownership",
    "verification_status": "Income verification",
}
USER_ENTERED = {"loan_amnt", "term_months", "int_rate", "annual_inc", "dti", "fico_avg",
                "purpose", "home_ownership"}
DERIVED = {"installment", "loan_to_income", "payment_to_income"}
SWEEP_VARIABLES: Dict[str, str] = {
    "fico_avg": "FICO score",
    "dti": "Debt-to-income (DTI, %)",
    "int_rate": "Interest rate (%)",
    "annual_inc": "Annual income ($)",
    "loan_amnt": "Loan amount ($)",
}

LADDER_AXIS_FLOOR = 0.50      # ladder always covers at least 0-50 %
SHAP_EPS = 1e-6               # |log-odds| below this is treated as neutral
SHAP_ADDITIVITY_TOL = 1e-3    # bias + sum(contrib) must reproduce raw logit within this

# --------------------------------------------------------------------------- #
# Theme / palette (light + dark compatible)
# --------------------------------------------------------------------------- #
PALETTE_LIGHT = {
    "bg": "#ffffff", "surface": "#f1f5f9", "border": "#cbd5e1", "text": "#0f172a",
    "muted": "#64748b", "steel": "#2f5d8a", "amber": "#b45309", "crimson": "#b91c1c",
    "ok": "#15803d", "hl": "rgba(180,83,9,0.16)",
}
PALETTE_DARK = {
    "bg": "#0e1117", "surface": "#161d29", "border": "#334155", "text": "#e2e8f0",
    "muted": "#94a3b8", "steel": "#7aa7d9", "amber": "#f59e0b", "crimson": "#f87171",
    "ok": "#4ade80", "hl": "rgba(245,158,11,0.22)",
}


def _theme_is_dark() -> bool:
    try:  # Streamlit >= 1.46
        t = st.context.theme.type
        if t in ("dark", "light"):
            return t == "dark"
    except Exception:  # noqa: BLE001
        pass
    try:
        return str(st.get_option("theme.base")).lower() == "dark"
    except Exception:  # noqa: BLE001
        return False


def pal() -> Dict[str, str]:
    return PALETTE_DARK if _theme_is_dark() else PALETTE_LIGHT


_CSS = Template("""
<style>
.block-container{padding-top:1.1rem;padding-bottom:2rem;max-width:1500px;}
h1{font-size:1.45rem !important;letter-spacing:-0.01em;margin-bottom:0.1rem;}
h2,h3{font-size:1.05rem !important;letter-spacing:0.01em;}
[data-testid="stMetricLabel"] p{font-size:0.66rem;letter-spacing:0.08em;text-transform:uppercase;color:$muted;}
[data-testid="stMetricValue"],[data-testid="stMetricDelta"]{
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-variant-numeric:tabular-nums;}
[data-testid="stMetricValue"]{font-size:1.45rem;}
[data-testid="stMetric"]{border:1px solid $border;border-radius:4px;padding:6px 10px;background:$surface;}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-variant-numeric:tabular-nums;}
.dossier{display:flex;flex-wrap:wrap;border:1px solid $border;border-radius:4px;background:$surface;}
.dossier .cell{padding:5px 14px;border-right:1px solid $border;min-width:104px;}
.dossier .cell:last-child{border-right:none;}
.cell .k{font-size:0.62rem;letter-spacing:0.09em;text-transform:uppercase;color:$muted;}
.cell .v{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-variant-numeric:tabular-nums;
  font-size:1.0rem;font-weight:600;color:$text;white-space:nowrap;}
div[data-testid="stElementContainer"]:has(.dossier),div.element-container:has(.dossier){
  position:sticky;top:3.5rem;z-index:990;background:$bg;padding:4px 0 6px 0;}
.audit{border:1px solid $border;border-left:3px solid var(--st-color);background:$surface;
  border-radius:3px;padding:7px 12px;margin:6px 0 10px 0;}
.audit .head{font-size:0.68rem;letter-spacing:0.1em;text-transform:uppercase;color:$muted;margin-bottom:3px;}
.arow{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:3px 0;}
.ak{min-width:128px;font-size:0.64rem;letter-spacing:0.08em;text-transform:uppercase;color:$muted;}
.chip{display:inline-block;padding:1px 7px;border:1px solid $border;border-radius:3px;
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:0.72rem;color:$text;}
.chip.ok{color:$ok;border-color:$ok;} .chip.warn{color:$amber;border-color:$amber;}
.chip.bad{color:$crimson;border-color:$crimson;}
.bandcard{padding:10px 16px;border-radius:4px;border:1px solid $border;}
</style>
""")


def inject_css(p: Dict[str, str]) -> None:
    st.markdown(_CSS.substitute(**p), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Generic helpers (IO guards, tables, figures)
# --------------------------------------------------------------------------- #
def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _read_csv(path: Path) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(path) if path.exists() else None
    except Exception:  # noqa: BLE001 - optional display asset
        return None


def _ensure_cols(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Return df with every column in `cols` present (missing ones become NaN, never invented)."""
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            out[c] = np.nan
    return out


def _as_bool(v) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    return str(v).strip().lower() in ("true", "1", "yes")


def _pct(x, digits: int = 1) -> str:
    try:
        return "–" if x is None or not np.isfinite(float(x)) else f"{float(x):.{digits}%}"
    except (TypeError, ValueError):
        return "–"


def styled(df: pd.DataFrame, pct=(), dec2=(), dec4=(), integer=()):
    """Styler that only formats columns that exist, coerces to numeric and renders NaN as an en dash."""
    d = df.copy()
    fmt: Dict[str, str] = {}
    for cols, f in ((pct, "{:.1%}"), (dec2, "{:.2f}"), (dec4, "{:.4f}"), (integer, "{:,.0f}")):
        for c in cols:
            if c in d.columns:
                d[c] = pd.to_numeric(d[c], errors="coerce")
                fmt[c] = f
    sty = d.style.format(formatter=fmt or None, na_rep="–")
    try:
        sty = sty.hide(axis="index")
    except Exception:  # noqa: BLE001
        pass
    return sty


def show_df(obj, **kw) -> None:
    try:
        st.dataframe(obj, hide_index=True, width="stretch", **kw)
    except Exception:  # noqa: BLE001 - older Streamlit
        st.dataframe(obj, hide_index=True, use_container_width=True, **kw)


def show_fig(fig) -> None:
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def _style_ax(fig, ax, p: Dict[str, str], grid_axis: Optional[str] = None) -> None:
    fig.patch.set_facecolor(p["bg"])
    ax.set_facecolor(p["bg"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(p["border"])
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=p["muted"], labelsize=8, width=0.8)
    ax.xaxis.label.set_color(p["muted"])
    ax.yaxis.label.set_color(p["muted"])
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=p["border"], linewidth=0.6, alpha=0.7)


def _chip(text: str, kind: str = "") -> str:
    return f'<span class="chip {kind}">{html_lib.escape(str(text))}</span>'


# --------------------------------------------------------------------------- #
# Asset loading (cached; refreshed automatically when artifacts are re-trained)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading models and artifacts...")
def load_assets(_key: Tuple[float, ...]) -> dict:
    """Load calibrated + raw LightGBM, training artifacts and risk-band spec."""
    cal = joblib.load(LGBM_CAL_MODEL_PATH)
    raw = joblib.load(LGBM_RAW_MODEL_PATH)
    art = json.loads(ARTIFACTS_PATH.read_text(encoding="utf-8"))

    if RISK_BANDS_JSON_PATH.exists():
        spec = json.loads(RISK_BANDS_JSON_PATH.read_text(encoding="utf-8"))
    else:  # fallback to the constants used by scoring_fairness.py
        spec = {
            "edges": BAND_EDGES,
            "bands": [
                {"band": n, "label": BAND_LABELS[n], "pd_lower": BAND_EDGES[i],
                 "pd_upper": BAND_EDGES[i + 1], "range_text": band_range_text(i),
                 "color": BAND_COLORS[i]}
                for i, n in enumerate(BAND_NAMES)
            ],
            "approval_threshold": DEFAULT_APPROVAL_THRESHOLD,
            "probability_column": "prob_lgbm_cal",
            "calibration_method": art.get("calibration", {}).get("method", "unknown"),
        }
        spec["_fallback"] = True
    return {"cal": cal, "raw": raw, "art": art, "spec": spec}


def require_artifacts() -> dict:
    missing = [p for p in (LGBM_CAL_MODEL_PATH, LGBM_RAW_MODEL_PATH, ARTIFACTS_PATH) if not p.exists()]
    if missing:
        st.title("P2P Credit Risk Workbench")
        st.error("Model artifacts not found. Run the pipeline first (from the project root):")
        st.code(
            "python -m src.data_prep\n"
            "python -m src.train_evaluate\n"
            "python -m src.scoring_fairness\n"
            "streamlit run app/streamlit_app.py",
            language="bash",
        )
        st.caption("Missing: " + ", ".join(_rel(p) for p in missing))
        st.stop()
    key = tuple(_mtime(p) for p in (LGBM_CAL_MODEL_PATH, LGBM_RAW_MODEL_PATH, ARTIFACTS_PATH,
                                    RISK_BANDS_JSON_PATH))
    return load_assets(key)


# --------------------------------------------------------------------------- #
# Feature construction (mirrors src/data_prep.py logic)
# --------------------------------------------------------------------------- #
def build_feature_frame(art: dict, inputs: Dict[str, object]) -> pd.DataFrame:
    """One-row frame in the exact training feature order; unspecified features = training median/mode.
    Features the dataset does not contain stay NaN (never filled with invented values)."""
    cols: List[str] = art.get("feature_names_raw", MODEL_FEATURES)
    row = dict(art["numeric_defaults"])
    row.update(art["categorical_defaults"])
    row.update(inputs)
    row["installment"] = float(
        compute_installment(row["loan_amnt"], row["int_rate"], row["term_months"])
    )
    df = pd.DataFrame([row])
    df = add_ratio_features(df)  # loan_to_income, payment_to_income
    for feature in art.get("unavailable_model_features", []):
        if feature in df.columns:
            df[feature] = np.nan
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    return df[cols]


def predict_pd(model, X: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict_proba(X)[:, 1], 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Risk bands
# --------------------------------------------------------------------------- #
def assign_band(pd_value: float, spec: dict) -> dict:
    edges = spec["edges"]
    idx = int(np.digitize([pd_value], np.asarray(edges[1:-1], dtype=float), right=False)[0])
    return spec["bands"][min(max(idx, 0), len(spec["bands"]) - 1)]


def _text_color(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#111111" if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else "#ffffff"


def ladder_axis_max(pd_value: float, floor: float = LADDER_AXIS_FLOOR) -> float:
    """Axis upper bound = max(floor, PD rounded up to the next 5 %), with headroom for the marker label."""
    if pd_value is None or not np.isfinite(pd_value):
        return floor
    top = max(floor, float(np.ceil(pd_value / 0.05) * 0.05))
    if pd_value >= top - 0.01:
        top += 0.05
    return min(top, 1.0)


def plot_band_ladder(pd_value: float, spec: dict, max_axis: float = LADDER_AXIS_FLOOR):
    p = pal()
    axis_max = ladder_axis_max(pd_value, max_axis)
    fig, ax = plt.subplots(figsize=(8.5, 1.55), dpi=130)
    _style_ax(fig, ax, p)
    for b in spec["bands"]:
        lo, hi = float(b["pd_lower"]), min(float(b["pd_upper"]), axis_max)
        if hi <= lo:
            continue
        ax.barh(0, hi - lo, left=lo, color=b["color"], edgecolor=p["bg"], linewidth=1.5, height=0.6)
        ax.text((lo + hi) / 2, 0, b["band"], ha="center", va="center", fontsize=11,
                fontweight="bold", color=_text_color(b["color"]))
    x = min(max(pd_value, 0.0), axis_max)
    ax.plot([x], [0.42], marker="v", color=p["text"], markersize=12, clip_on=False)
    ha = "right" if x > 0.93 * axis_max else ("left" if x < 0.07 * axis_max else "center")
    ax.text(x, 0.62, f"{pd_value:.1%}", ha=ha, va="bottom", fontsize=10, fontweight="bold",
            color=p["text"], family="monospace")

    ticks = [float(t) for t in spec["edges"][:-1]]
    if axis_max > 0.5 + 1e-9:
        ticks.append(0.50)
    ticks.append(axis_max)
    kept: List[float] = []
    for t in sorted(set(round(t, 4) for t in ticks)):
        if not kept or t - kept[-1] >= 0.02:
            kept.append(t)
    if kept[-1] != round(axis_max, 4):          # always keep the axis end tick
        kept[-1] = round(axis_max, 4)
    ax.set_xticks(kept)
    ax.set_xticklabels([f"{t:.0%}" for t in kept], fontsize=8.5, family="monospace")
    ax.set_xlim(0, axis_max)
    ax.set_ylim(-0.4, 0.95)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Calibrated probability of default", fontsize=8.5)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Risk drivers (LightGBM native SHAP values on the raw pipeline)
# --------------------------------------------------------------------------- #
def _map_to_raw_feature(name: str, numeric: List[str], categorical: List[str]) -> str:
    for prefix in ("num__", "cat__", "remainder__"):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    if name in numeric:
        return name
    for cat in categorical:
        if name.startswith(cat + "_"):
            return cat
    return name


def compute_drivers(raw_pipe, art: dict, X: pd.DataFrame, overrides: set) -> Tuple[pd.DataFrame, float]:
    """Per-feature contributions (log-odds) via LightGBM ``pred_contrib`` (TreeSHAP)."""
    pre = raw_pipe.named_steps["preprocessor"]
    clf = raw_pipe.named_steps["classifier"]
    numeric = art.get("numeric_features", NUMERIC_FEATURES)
    categorical = art.get("categorical_features", CATEGORICAL_FEATURES)
    unavailable = set(art.get("unavailable_model_features", []))

    Xt = pre.transform(X)
    if hasattr(Xt, "toarray"):  # sparse output from one-hot encoders
        Xt = Xt.toarray()
    names = pre.get_feature_names_out().tolist()
    contrib = clf.booster_.predict(Xt, pred_contrib=True)
    if hasattr(contrib, "toarray"):
        contrib = contrib.toarray()
    contrib = np.asarray(contrib)[0]
    bias, contrib = float(contrib[-1]), contrib[:-1]

    agg: Dict[str, float] = {}
    for n, c in zip(names, contrib):
        f = _map_to_raw_feature(n, numeric, categorical)
        agg[f] = agg.get(f, 0.0) + float(c)

    rows = []
    for f, c in agg.items():
        if f in unavailable:
            src = "Unavailable in dataset"
        elif f in USER_ENTERED:
            src = "You entered"
        elif f in DERIVED:
            src = "Derived from inputs"
        elif f in overrides:
            src = "You entered (advanced)"
        else:
            src = "Assumed (training median/mode)"
        rows.append({"feature": f, "value": X.iloc[0][f] if f in X.columns else np.nan,
                     "source": src, "contribution": c})
    out = pd.DataFrame(rows, columns=["feature", "value", "source", "contribution"])
    out["abs"] = out["contribution"].abs()
    out = out.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)
    return out, bias


def fmt_value(feature: str, v) -> str:
    if feature in CATEGORICAL_FEATURES:
        return str(v)
    try:
        if pd.isna(v):
            return "n/a"
    except (TypeError, ValueError):
        return str(v)
    if feature in ("loan_to_income", "payment_to_income"):
        return f"{v:.1%}"
    if feature in ("loan_amnt", "annual_inc", "installment", "revol_bal"):
        return f"${v:,.0f}"
    if feature in ("int_rate", "dti", "revol_util"):
        return f"{v:.1f}%"
    if feature == "term_months":
        return f"{v:.0f} mo"
    if feature == "fico_avg":
        return f"{v:.0f}"
    if feature in ("emp_length_years", "credit_history_years"):
        return f"{v:.0f} yrs"
    return f"{v:,.1f}"


def plot_drivers(drivers: pd.DataFrame, top_n: int = 8):
    p = pal()
    top = drivers.head(top_n).iloc[::-1]
    labels = [f"{FEATURE_LABELS.get(f, f)}\n= {fmt_value(f, v)}" for f, v in zip(top["feature"], top["value"])]
    colors = [p["crimson"] if c > 0 else p["steel"] for c in top["contribution"]]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * max(len(top), 1) + 1.2), dpi=130)
    _style_ax(fig, ax, p, grid_axis="x")
    ax.barh(range(len(top)), top["contribution"], color=colors, alpha=0.92, height=0.62)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(labels, fontsize=8.0, color=p["text"])
    ax.axvline(0, color=p["text"], linewidth=0.9)
    m = float(top["contribution"].abs().max()) if len(top) else 0.0
    if m > 0:
        ax.set_xlim(-m * 1.3, m * 1.3)
        for i, c in enumerate(top["contribution"]):
            ax.text(c + (0.03 * m if c >= 0 else -0.03 * m), i, f"{c:+.3f}", va="center",
                    ha="left" if c >= 0 else "right", fontsize=7.5, color=p["muted"], family="monospace")
    ax.set_xlabel("Contribution to default log-odds  (right = raises risk, left = lowers risk)", fontsize=8.3)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Sidebar inputs
# --------------------------------------------------------------------------- #
def _clamp_default(art: dict, feat: str, lo: float, hi: float, step: float = 1.0) -> float:
    v = float(art["numeric_defaults"].get(feat, (lo + hi) / 2))
    if not np.isfinite(v):
        v = (lo + hi) / 2
    v = min(max(v, lo), hi)
    return round(v / step) * step if step else v


def sidebar_inputs(art: dict) -> Tuple[Dict[str, object], set]:
    st.sidebar.header("Borrower details")
    opts = art["categorical_options"]
    unavailable = set(art.get("unavailable_model_features", []))

    loan_amnt = st.sidebar.number_input(
        "Loan amount ($)", min_value=1_000, max_value=40_000, step=250,
        value=int(_clamp_default(art, "loan_amnt", 1_000, 40_000, 250)),
    )
    term = st.sidebar.radio("Term (months)", [36, 60], horizontal=True, index=0)
    int_rate = st.sidebar.slider(
        "Interest rate (%)", 5.0, 31.0,
        float(round(_clamp_default(art, "int_rate", 5.0, 31.0, 0.0), 1)), 0.1,
    )
    annual_inc = st.sidebar.number_input(
        "Annual income ($)", min_value=10_000, max_value=1_000_000, step=1_000,
        value=int(_clamp_default(art, "annual_inc", 10_000, 1_000_000, 1_000)),
    )
    dti = st.sidebar.slider(
        "Debt-to-income, DTI (%)", 0.0, 60.0,
        float(round(_clamp_default(art, "dti", 0.0, 60.0, 0.0), 1)), 0.5,
    )
    fico = None
    if "fico_avg" not in unavailable:
        fico = st.sidebar.slider(
            "FICO score", 600, 850, int(_clamp_default(art, "fico_avg", 600, 850, 5)), 5,
        )
    else:
        st.sidebar.caption("FICO is unavailable in this dataset and is not used for scoring.")
    purposes = opts.get("purpose", ["debt_consolidation"])
    purpose = st.sidebar.selectbox(
        "Loan purpose", purposes,
        index=purposes.index(art["categorical_defaults"].get("purpose", purposes[0]))
        if art["categorical_defaults"].get("purpose") in purposes else 0,
        format_func=lambda s: s.replace("_", " ").title(),
    )
    homes = opts.get("home_ownership", ["RENT", "MORTGAGE", "OWN"])
    home = st.sidebar.selectbox(
        "Home ownership", homes,
        index=homes.index(art["categorical_defaults"].get("home_ownership", homes[0]))
        if art["categorical_defaults"].get("home_ownership") in homes else 0,
    )

    inputs: Dict[str, object] = {
        "loan_amnt": float(loan_amnt),
        "term_months": float(term),
        "int_rate": float(int_rate),
        "annual_inc": float(annual_inc),
        "dti": float(dti),
        "purpose": purpose,
        "home_ownership": home,
    }
    if fico is not None:
        inputs["fico_avg"] = float(fico)

    overrides: set = set()
    with st.sidebar.expander("Advanced: other credit-file details (optional)"):
        st.caption("Leave off to use training-population medians / most frequent categories.")
        if st.checkbox("Provide additional details", value=False):
            ver_opts = opts.get("verification_status", ["Not Verified"])
            ver_def = art["categorical_defaults"].get("verification_status", ver_opts[0])
            inputs["verification_status"] = st.selectbox(
                "Income verification", ver_opts,
                index=ver_opts.index(ver_def) if ver_def in ver_opts else 0)
            inputs["emp_length_years"] = float(st.slider(
                "Employment length (yrs)", 0, 10, int(_clamp_default(art, "emp_length_years", 0, 10))))
            if "credit_history_years" not in unavailable:
                inputs["credit_history_years"] = float(st.slider(
                    "Credit history (yrs)", 0, 50, int(_clamp_default(art, "credit_history_years", 0, 50))))
            inputs["revol_util"] = float(st.slider(
                "Revolving utilisation (%)", 0, 150, int(_clamp_default(art, "revol_util", 0, 150))))
            if "inq_last_6mths" not in unavailable:
                inputs["inq_last_6mths"] = float(st.slider(
                    "Credit inquiries (6 mo)", 0, 8, int(_clamp_default(art, "inq_last_6mths", 0, 8))))
            if "delinq_2yrs" not in unavailable:
                inputs["delinq_2yrs"] = float(st.slider(
                    "Delinquencies (2 yrs)", 0, 10, int(_clamp_default(art, "delinq_2yrs", 0, 10))))
            inputs["pub_rec"] = float(st.slider(
                "Public records", 0, 5, int(_clamp_default(art, "pub_rec", 0, 5))))
            inputs["open_acc"] = float(st.slider(
                "Open credit lines", 2, 40, int(_clamp_default(art, "open_acc", 2, 40))))
            inputs["mort_acc"] = float(st.slider(
                "Mortgage accounts", 0, 10, int(_clamp_default(art, "mort_acc", 0, 10))))
            overrides = {"verification_status", "emp_length_years", "credit_history_years", "revol_util",
                         "inq_last_6mths", "delinq_2yrs", "pub_rec", "open_acc", "mort_acc"}
    return inputs, overrides


# --------------------------------------------------------------------------- #
# Scoring + audit (computed once per rerun, shared by dossier bar, audit strip and tabs)
# --------------------------------------------------------------------------- #
def _base_rate(art: dict) -> float:
    try:
        return float(art["splits"]["test_default_rate"])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def input_range_audit(art: dict, X: pd.DataFrame) -> List[dict]:
    """Inputs outside the training p05-p95 range. EXTRAPOLATION = further than 0.5x the p05-p95 span
    beyond either bound (heuristic; only p05/p50/p95 are stored in the artifacts)."""
    flagged: List[dict] = []
    for f, q in (art.get("numeric_quantiles") or {}).items():
        if f not in X.columns or not isinstance(q, dict):
            continue
        try:
            v, lo, hi = float(X.iloc[0][f]), float(q["p05"]), float(q["p95"])
        except (KeyError, TypeError, ValueError):
            continue
        if not np.isfinite(v) or lo <= v <= hi:
            continue
        span = max(hi - lo, 1e-9)
        severe = v < lo - 0.5 * span or v > hi + 0.5 * span
        flagged.append({"feature": f, "value": v, "p05": lo, "p95": hi,
                        "side": "below" if v < lo else "above",
                        "severity": "EXTRAPOLATION" if severe else "TAIL"})
    return flagged


def out_of_range_notes(art: dict, X: pd.DataFrame) -> List[str]:
    notes = []
    for r in input_range_audit(art, X):
        f = r["feature"]
        notes.append(f"{FEATURE_LABELS.get(f, f)} = {fmt_value(f, r['value'])} is outside the central 90% of the "
                     f"training population ({fmt_value(f, r['p05'])} to {fmt_value(f, r['p95'])}) "
                     f"[{r['severity']}].")
    return notes


def compute_score(assets: dict, inputs: Dict[str, object], overrides: set) -> dict:
    art, spec = assets["art"], assets["spec"]
    X = build_feature_frame(art, inputs)
    pd_cal = float(predict_pd(assets["cal"], X)[0])
    pd_raw = float(predict_pd(assets["raw"], X)[0])
    band = assign_band(pd_cal, spec)
    try:
        drivers, bias = compute_drivers(assets["raw"], art, X, overrides)
        err = None
    except Exception as exc:  # noqa: BLE001
        drivers, bias, err = None, float("nan"), str(exc)
    gap = float("nan")
    if drivers is not None:
        pr = float(np.clip(pd_raw, 1e-12, 1 - 1e-12))
        gap = abs(bias + float(drivers["contribution"].sum()) - float(np.log(pr / (1 - pr))))
    thr = float(spec.get("approval_threshold", DEFAULT_APPROVAL_THRESHOLD))
    return {"X": X, "pd_cal": pd_cal, "pd_raw": pd_raw, "band": band, "drivers": drivers, "bias": bias,
            "driver_error": err, "shap_gap": gap, "base_rate": _base_rate(art),
            "approve_thr": thr, "approved": pd_cal < thr}


_METHOD_RE = re.compile(r"\(([A-Za-z_]+)\)\s*$")


def _norm_method(m) -> Optional[str]:
    if m is None:
        return None
    s = str(m).strip().lower()
    return None if s in ("", "unknown", "none", "nan") else s


def infer_model_calibration(model) -> Optional[str]:
    """Best-effort introspection of the fitted CalibratedClassifierCV (isotonic vs sigmoid)."""
    try:
        ccs = getattr(model, "calibrated_classifiers_", None)
        if not ccs:
            return None
        cc = ccs[0]
        cal = getattr(cc, "calibrators", None)
        if cal is None:
            cal = getattr(cc, "calibrator", None)
        if isinstance(cal, (list, tuple)):
            cal = cal[0] if cal else None
        name = type(cal).__name__.lower()
        if "isotonic" in name:
            return "isotonic"
        if "sigmoid" in name:
            return "sigmoid"
    except Exception:  # noqa: BLE001
        pass
    return None


def comparison_method(comp: Optional[pd.DataFrame]) -> Optional[str]:
    if comp is None or "Model" not in comp.columns:
        return None
    for m in comp["Model"].astype(str):
        if "calibrated" in m.lower() and "raw" not in m.lower():
            hit = _METHOD_RE.search(m.strip())
            if hit:
                return hit.group(1).lower()
    return None


def build_audit(assets: dict, sc: dict) -> dict:
    art, spec, X = assets["art"], assets["spec"], sc["X"]
    comp = _read_csv(MODEL_COMPARISON_PATH)

    spec_fallback = bool(spec.get("_fallback"))
    sources = {
        "training_artifacts.json": _norm_method((art.get("calibration") or {}).get("method")),
        "risk_bands.json": None if spec_fallback else _norm_method(spec.get("calibration_method")),
        "fitted model object": infer_model_calibration(assets["cal"]),
        "model_comparison.csv": comparison_method(comp),
    }
    known = {v for v in sources.values() if v}
    mismatch = len(known) > 1
    unverified = sum(1 for v in sources.values() if v) < 2

    cols = art.get("feature_names_raw", MODEL_FEATURES)
    unavailable = list(art.get("unavailable_model_features", []))
    nan_cols = [c for c in cols if c in X.columns and X[c].isna().all()]
    audit_cols = list(art.get("audit_columns", []))
    avail_audit = art.get("available_audit_columns")
    missing_audit = [c for c in audit_cols if avail_audit is not None and c not in avail_audit]

    ood = input_range_audit(art, X)
    url = art.get("source_url")
    data_mode = str(art.get("data_mode", "not recorded"))

    expected = [RISK_BANDS_JSON_PATH, MODEL_COMPARISON_PATH, BAND_VALIDATION_PATH, FAIRNESS_METRICS_PATH,
                FAIRNESS_PLOT_PATH, ROC_PR_PLOT_PATH, CALIBRATION_PLOT_PATH, EDA_SUMMARY_PATH, EDA_OVERVIEW_PATH]
    missing_files = [_rel(p) for p in expected if not p.exists()]

    blocking: List[str] = []
    warns: List[str] = []
    if not url:
        blocking.append("Dataset provenance URL is not recorded in training_artifacts.json.")
    if data_mode.lower().startswith("synth"):
        blocking.append("Artifacts were trained on SYNTHETIC data; results are not public-data results.")
    if mismatch:
        blocking.append("Calibration method disagrees across artifacts: "
                        + ", ".join(f"{k}={v or 'n/a'}" for k, v in sources.items()) + ".")
    if ood:
        sev = "EXTRAPOLATION" if any(r["severity"] == "EXTRAPOLATION" for r in ood) else "TAIL"
        blocking.append(f"{len(ood)} input(s) outside the training p05–p95 range ({sev}): "
                        + ", ".join(FEATURE_LABELS.get(r["feature"], r["feature"]) for r in ood)
                        + ". Out-of-distribution score; do not use for decisions.")
    if unverified and not mismatch:
        warns.append("Calibration method could be verified from fewer than two independent sources.")
    if spec_fallback:
        warns.append("risk_bands.json missing: using built-in band constants.")
    if sc["driver_error"]:
        warns.append(f"TreeSHAP drivers unavailable: {sc['driver_error']}")
    elif np.isfinite(sc["shap_gap"]) and sc["shap_gap"] > SHAP_ADDITIVITY_TOL:
        warns.append(f"TreeSHAP additivity gap {sc['shap_gap']:.2e} exceeds {SHAP_ADDITIVITY_TOL:.0e}: "
                     "driver log-odds do not reproduce the raw model score.")
    if unavailable:
        warns.append("Unavailable model inputs: " + ", ".join(unavailable) + " (kept missing, not imputed by the UI).")
    if missing_audit:
        warns.append("Audit columns unavailable: " + ", ".join(missing_audit) + ".")
    if missing_files:
        warns.append("Missing result files: " + ", ".join(missing_files) + ".")

    status = "NON-PRODUCTION" if blocking else ("REVIEW" if warns else "NOMINAL")
    return {"sources": sources, "mismatch": mismatch, "unverified": unverified, "unavailable": unavailable,
            "nan_cols": nan_cols, "missing_audit": missing_audit, "ood": ood, "url": url,
            "data_mode": data_mode, "missing_files": missing_files, "blocking": blocking,
            "warns": warns, "status": status, "comp": comp,
            "delta_pp": (sc["pd_cal"] - sc["pd_raw"]) * 100.0,
            "ratio": sc["pd_cal"] / sc["pd_raw"] if sc["pd_raw"] > 0 else float("nan")}


def _status_kind(status: str) -> str:
    return {"NOMINAL": "ok", "REVIEW": "warn", "NON-PRODUCTION": "bad"}.get(status, "")


def render_dossier(assets: dict, sc: dict, audit: dict) -> None:
    p = pal()
    band = sc["band"]
    rel = f"{sc['pd_cal'] / sc['base_rate']:.2f}×" if np.isfinite(sc["base_rate"]) and sc["base_rate"] > 0 else "n/a"
    method = audit["sources"].get("training_artifacts.json") or "n/a"

    def cell(k: str, v: str, style: str = "") -> str:
        return (f'<div class="cell" style="{style}"><div class="k">{html_lib.escape(k)}</div>'
                f'<div class="v">{v}</div></div>')

    cells = [
        cell("PD · calibrated", f"{sc['pd_cal']:.2%}"),
        cell("Band", html_lib.escape(f"{band['band']} · {band['label']}"),
             f"border-left:4px solid {band['color']};"),
        cell("Decision", "APPROVE" if sc["approved"] else "DECLINE"),
        cell("PD · raw", f"{sc['pd_raw']:.2%}"),
        cell("Δ cal − raw", f"{audit['delta_pp']:+.2f} pp"),
        cell("vs portfolio", rel),
        cell("Calibration", html_lib.escape(method)),
        cell("Data", html_lib.escape(audit["data_mode"])),
        cell("Audit", _chip(audit["status"], _status_kind(audit["status"]))),
    ]
    st.markdown('<div class="dossier">' + "".join(cells) + "</div>", unsafe_allow_html=True)


def render_audit_strip(assets: dict, sc: dict, audit: dict) -> None:
    p = pal()
    art = assets["art"]
    color = {"ok": p["ok"], "warn": p["amber"], "bad": p["crimson"]}.get(_status_kind(audit["status"]), p["muted"])

    # calibration row
    vals = [v for v in audit["sources"].values() if v]
    ref = max(set(vals), key=vals.count) if vals else None
    cal_chips = []
    for k, v in audit["sources"].items():
        kind = "warn" if v is None else ("ok" if v == ref and not audit["mismatch"] else "bad")
        cal_chips.append(_chip(f"{k}: {v or 'n/a'}", kind))

    # missing columns row
    miss_chips = [_chip(c, "warn") for c in audit["unavailable"]]
    extra_nan = [c for c in audit["nan_cols"] if c not in audit["unavailable"]]
    miss_chips += [_chip(f"{c} (NaN in frame)", "warn") for c in extra_nan]
    miss_chips += [_chip(f"{c} (audit col)", "warn") for c in audit["missing_audit"]]
    if not miss_chips:
        miss_chips = [_chip("none", "ok")]

    # provenance row
    prov = [
        _chip(f"url: {audit['url']}", "ok") if audit["url"] else _chip("url: NOT RECORDED", "bad"),
        _chip(f"file: {art.get('source_file') or 'not recorded'}", "" if art.get("source_file") else "warn"),
        _chip(f"mode: {audit['data_mode']}", "bad" if audit["data_mode"].lower().startswith("synth") else ""),
        _chip(f"trained: {art.get('created_utc', 'n/a')}"),
    ]

    # OOD row
    if audit["ood"]:
        ood_chips = [_chip(f"{FEATURE_LABELS.get(r['feature'], r['feature'])} {r['side']} p05–p95 [{r['severity']}]",
                           "bad" if r["severity"] == "EXTRAPOLATION" else "warn") for r in audit["ood"]]
    else:
        ood_chips = [_chip("all inputs inside training p05–p95", "ok")]

    ratio_txt = f"×{audit['ratio']:.3f}" if np.isfinite(audit["ratio"]) else "n/a"
    delta_kind = "warn" if abs(audit["delta_pp"]) >= 2.0 else "ok"
    shap_kind = "ok" if (np.isfinite(sc["shap_gap"]) and sc["shap_gap"] <= SHAP_ADDITIVITY_TOL) else "warn"
    shap_txt = f"{sc['shap_gap']:.1e}" if np.isfinite(sc["shap_gap"]) else "n/a"

    def row(k: str, chips: List[str]) -> str:
        return f'<div class="arow"><span class="ak">{k}</span>{"".join(chips)}</div>'

    body = "".join([
        f'<div class="head">Artifact &amp; calibration audit · status {html_lib.escape(audit["status"])}</div>',
        row("Calibration method", cal_chips),
        row("Raw → calibrated", [_chip(f"raw {sc['pd_raw']:.2%}"), _chip(f"cal {sc['pd_cal']:.2%}"),
                                 _chip(f"Δ {audit['delta_pp']:+.2f} pp", delta_kind), _chip(ratio_txt),
                                 _chip(f"SHAP additivity gap {shap_txt}", shap_kind)]),
        row("Unavailable / missing", miss_chips),
        row("Provenance", prov),
        row("Input range", ood_chips),
    ])
    st.markdown(f'<div class="audit" style="--st-color:{color}">{body}</div>', unsafe_allow_html=True)

    if audit["blocking"]:
        st.error("**NON-PRODUCTION / OOD WARNING**\n\n" + "\n".join(f"- {m}" for m in audit["blocking"]))
    if audit["warns"]:
        with st.expander(f"Audit notes ({len(audit['warns'])})", expanded=audit["status"] == "REVIEW"):
            for m in audit["warns"]:
                st.write("• " + m)


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
def _driver_line(arrow: str, r: pd.Series) -> str:
    c = float(r["contribution"])
    m = float(np.exp(c))
    return (f"- {arrow} **{FEATURE_LABELS.get(r['feature'], r['feature'])}** "
            f"`{fmt_value(r['feature'], r['value'])}` · `{c:+.3f}` log-odds · "
            f"odds ×`{m:.3f}` (`{m - 1:+.1%}`) · _{r['source']}_")


def tab_score(assets: dict, inputs: Dict[str, object], overrides: set, sc: dict, audit: dict) -> None:
    art, spec = assets["art"], assets["spec"]
    unavailable = art.get("unavailable_model_features", [])
    if unavailable:
        st.warning(
            "This dataset does not contain these model inputs: "
            + ", ".join(FEATURE_LABELS.get(name, name) for name in unavailable)
            + ". They remain missing; the model does not invent values for them."
        )
    X = sc["X"]
    pd_cal, pd_raw, band = sc["pd_cal"], sc["pd_raw"], sc["band"]
    base_rate, approve_thr, approved = sc["base_rate"], sc["approve_thr"], sc["approved"]
    has_base = np.isfinite(base_rate) and base_rate > 0

    c1, c2, c3 = st.columns([1.1, 1.4, 1.2])
    with c1:
        st.metric("Predicted default probability", f"{pd_cal:.1%}",
                  delta=(f"{pd_cal / base_rate:.2f}x portfolio average ({base_rate:.1%})" if has_base
                         else "portfolio average n/a"),
                  delta_color="off")
        st.caption(f"Calibrated LightGBM ({spec.get('calibration_method', 'unknown')}). "
                   f"Uncalibrated LightGBM: {pd_raw:.1%}.")
    with c2:
        color = band["color"]
        st.markdown(
            f"<div class='bandcard' style='background:{color};color:{_text_color(color)};'>"
            f"<div style='font-size:0.72rem;letter-spacing:0.08em;text-transform:uppercase;opacity:0.9;'>"
            f"Credit risk band</div>"
            f"<div style='font-size:1.6rem;font-weight:700;'>Band {band['band']} · {band['label']}</div>"
            f"<div class='mono' style='font-size:0.85rem;'>PD range {band['range_text']}</div></div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.metric("Suggested decision", "Approve" if approved else "Decline",
                  delta=f"policy: decline if PD ≥ {approve_thr:.0%}", delta_color="off")
        st.caption("Illustrative rule from the fairness audit, not a lending decision.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("PD · raw LightGBM", f"{pd_raw:.2%}")
    k2.metric("Δ calibrated − raw", f"{audit['delta_pp']:+.2f} pp")
    k3.metric("Odds ratio vs raw",
              f"×{(pd_cal / (1 - pd_cal)) / (pd_raw / (1 - pd_raw)):.3f}"
              if 0 < pd_raw < 1 and 0 < pd_cal < 1 else "n/a")
    k4.metric("SHAP baseline PD",
              f"{1 / (1 + np.exp(-sc['bias'])):.1%}" if np.isfinite(sc["bias"]) else "n/a")

    show_fig(plot_band_ladder(pd_cal, spec))

    st.subheader("Key risk drivers")
    drivers = sc["drivers"]
    if drivers is None:
        st.warning(f"Could not compute risk drivers: {sc['driver_error']}")
    else:
        left, right = st.columns([1.15, 1])
        with left:
            show_fig(plot_drivers(drivers, top_n=8))
        with right:
            # Strict sign + magnitude ordering, taken directly from TreeSHAP contributions.
            raising_all = drivers[drivers["contribution"] > SHAP_EPS].sort_values("contribution", ascending=False)
            lowering_all = drivers[drivers["contribution"] < -SHAP_EPS].sort_values("contribution", ascending=True)
            st.markdown(f"**Raising risk** ({len(raising_all)})")
            if raising_all.empty:
                st.caption("None.")
            for _, r in raising_all.head(4).iterrows():
                st.markdown(_driver_line("▲", r))
            st.markdown(f"**Lowering risk** ({len(lowering_all)})")
            if lowering_all.empty:
                st.caption("None.")
            for _, r in lowering_all.head(4).iterrows():
                st.markdown(_driver_line("▼", r))
            net = float(drivers["contribution"].sum())
            st.caption(f"Σ raising = {raising_all['contribution'].sum():+.3f} · "
                       f"Σ lowering = {lowering_all['contribution'].sum():+.3f} · "
                       f"net vs baseline = {net:+.3f} log-odds (odds ×{np.exp(net):.3f}).")
        with st.expander("All feature contributions"):
            show = drivers.copy()
            show["Direction"] = np.where(show["contribution"] > SHAP_EPS, "▲ raises",
                                         np.where(show["contribution"] < -SHAP_EPS, "▼ lowers", "· neutral"))
            show["Feature"] = show["feature"].map(lambda f: FEATURE_LABELS.get(f, f))
            show["Value"] = [fmt_value(f, v) for f, v in zip(show["feature"], show["value"])]
            show["Log-odds impact"] = show["contribution"].round(4)
            show["Odds multiplier"] = np.exp(show["contribution"]).round(3)
            show_df(show[["Feature", "Value", "source", "Direction", "Log-odds impact", "Odds multiplier"]]
                    .rename(columns={"source": "Source"}))
        st.caption(
            "Drivers are TreeSHAP contributions (log-odds) from the raw LightGBM pipeline, relative to its "
            f"average training prediction (baseline PD ≈ {1 / (1 + np.exp(-sc['bias'])):.1%}). The calibrated "
            "probability is a monotone recalibration of the same score, so the ranking of drivers carries over. "
            "Features not entered are held at training medians/modes."
        )

    notes = out_of_range_notes(art, X)
    if notes:
        with st.expander(f"⚠ {len(notes)} input(s) unusual relative to the training population", expanded=True):
            for n in notes:
                st.write("• " + n)

    # ---- risk band reference -------------------------------------------------
    st.subheader("Risk band reference (temporal test set)")
    val = _read_csv(BAND_VALIDATION_PATH)
    band_names = [b["band"] for b in spec["bands"]]
    tbl = pd.DataFrame(
        [{"Band": b["band"], "Risk label": b["label"], "PD range": b["range_text"]} for b in spec["bands"]]
    )
    empty_bands: List[str] = []
    if val is not None and {"Band", "Observed Default Rate", "Loans", "Mean Predicted PD"} <= set(val.columns):
        v = val[val["Band"].isin(band_names)].drop_duplicates("Band").set_index("Band").copy()
        for c in ("Loans", "Observed Default Rate", "Mean Predicted PD"):
            v[c] = pd.to_numeric(v[c], errors="coerce")
        total = float(v["Loans"].fillna(0).sum())

        def _get(b, c):
            return v.loc[b, c] if b in v.index else np.nan

        tbl["Loans"] = tbl["Band"].map(lambda b: f"{int(_get(b, 'Loans')):,}" if pd.notna(_get(b, "Loans")) else "–")
        tbl["Share of loans"] = tbl["Band"].map(
            lambda b: _pct(_get(b, "Loans") / total) if total > 0 and pd.notna(_get(b, "Loans")) else "–")
        tbl["Mean predicted PD"] = tbl["Band"].map(lambda b: _pct(_get(b, "Mean Predicted PD")))
        tbl["Observed default rate"] = tbl["Band"].map(
            lambda b: _pct(_get(b, "Observed Default Rate")) if (pd.notna(_get(b, "Loans")) and _get(b, "Loans") > 0)
            else "–")
        empty_bands = [b for b in band_names if b in v.index and (pd.isna(_get(b, "Loans")) or _get(b, "Loans") == 0)]
    current = band["band"]

    def _hl(row):
        return [f"background-color: {pal()['hl']}; font-weight: 600" if row["Band"] == current else ""
                for _ in row]

    st.dataframe(tbl.style.apply(_hl, axis=1).hide(axis="index"))
    if val is None:
        st.caption("Run `python -m src.scoring_fairness` to add observed default rates per band.")
    if empty_bands:
        st.caption("Empty in the test set: " + ", ".join(f"Band {b}" for b in empty_bands)
                   + " (0 loans). Observed default rate is undefined there; it is not 0%.")

    # ---- what-if ---------------------------------------------------------------
    with st.expander("What-if sensitivity: how does the PD change with one input?"):
        sweep_opts = [k for k in SWEEP_VARIABLES if k in inputs and k not in set(unavailable)]
        if not sweep_opts:
            st.info("No sweepable inputs are available in this dataset.")
            return
        var = st.selectbox("Vary", sweep_opts, format_func=lambda k: SWEEP_VARIABLES[k])
        q = (art.get("numeric_quantiles") or {}).get(var, {}) or {}
        cur = float(inputs[var])
        lo = float(q.get("p05", cur * 0.5))
        hi = float(q.get("p95", cur * 1.5))
        p05, p95 = lo, hi
        if var == "fico_avg":
            lo, hi = min(lo, 640.0), max(hi, 800.0)
        if not hi > lo:
            lo, hi = cur * 0.5, cur * 1.5 + 1e-6
        grid = np.linspace(lo, hi, 25)
        frames = []
        for g in grid:
            tmp = dict(inputs)
            tmp[var] = float(g)
            frames.append(build_feature_frame(art, tmp))
        probs = predict_pd(assets["cal"], pd.concat(frames, ignore_index=True))
        p = pal()
        fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=130)
        _style_ax(fig, ax, p, grid_axis="y")
        for b in spec["bands"]:
            ax.axhspan(b["pd_lower"], min(b["pd_upper"], 1.0), color=b["color"], alpha=0.14, linewidth=0)
        if lo < p05:
            ax.axvspan(lo, p05, color=p["amber"], alpha=0.10, linewidth=0, label="outside training p05–p95")
        if hi > p95:
            ax.axvspan(p95, hi, color=p["amber"], alpha=0.10, linewidth=0)
        ax.plot(grid, probs, color=p["steel"], linewidth=2)
        ax.scatter([cur], [pd_cal], color=p["text"], zorder=5, label="Current borrower")
        ax.set_xlabel(SWEEP_VARIABLES[var])
        ax.set_ylabel("Calibrated PD")
        ymax = float(np.nanmax(probs)) if np.isfinite(probs).any() else 0.4
        ax.set_ylim(0, min(1.0, max(0.40, ymax * 1.1, pd_cal * 1.1)))
        ax.legend(fontsize=8, frameon=False, labelcolor=p["text"])
        fig.tight_layout()
        show_fig(fig)
        st.caption("All other inputs held fixed (instalment and ratios recomputed). Shaded areas are risk bands; "
                   "amber shading marks values outside the training p05–p95 range.")


def tab_performance(assets: dict, audit: dict) -> None:
    art = assets["art"]
    s = art.get("splits", {}) or {}

    def _rng(key: str) -> str:
        r = s.get(key)
        return f"{r[0]} → {r[1]}" if isinstance(r, (list, tuple)) and len(r) >= 2 else "n/a"

    def _n(key: str) -> str:
        v = s.get(key)
        return f"{v:,}" if isinstance(v, (int, float)) else "n/a"

    st.subheader("Model comparison on the temporal test set")
    dr = s.get("test_default_rate")
    st.caption(
        f"Fit: {_rng('fit_date_range')} ({_n('n_fit')} loans) · "
        f"Calibration: {_rng('cal_date_range')} ({_n('n_cal')}) · "
        f"Test: {_rng('test_date_range')} ({_n('n_test')}, default rate {_pct(dr)})"
    )
    comp = audit.get("comp")
    if comp is not None and len(comp):
        metric_cols = [c for c in comp.columns if c != "Model"]
        sty = styled(comp, dec4=metric_cols)
        higher = [c for c in ("ROC-AUC", "PR-AUC", "F1-Score (t=0.50)", "F1-Score (tuned)") if c in comp.columns]
        lower = [c for c in ("Log-Loss", "Brier Score", "ECE (10-bin)") if c in comp.columns]
        try:
            for c in higher:
                comp[c] = pd.to_numeric(comp[c], errors="coerce")
            for c in lower:
                comp[c] = pd.to_numeric(comp[c], errors="coerce")
            if higher:
                sty = sty.highlight_max(subset=higher, props="font-weight:700;text-decoration:underline;")
            if lower:
                sty = sty.highlight_min(subset=lower, props="font-weight:700;text-decoration:underline;")
        except Exception:  # noqa: BLE001
            pass
        st.dataframe(sty)
        st.caption("Underlined = best per metric (higher is better for AUC/PR/F1; lower for Log-Loss/Brier/ECE).")

        # calibrated - raw delta
        try:
            names = comp["Model"].astype(str)
            raw_row = comp[names.str.contains("Raw", case=False)].iloc[0]
            cal_row = comp[names.str.contains("Calibrated", case=False)].iloc[0]
            dcols = [c for c in ("Brier Score", "Log-Loss", "ECE (10-bin)") if c in comp.columns]
            if dcols:
                mcols = st.columns(len(dcols))
                for mc, c in zip(mcols, dcols):
                    d = float(cal_row[c]) - float(raw_row[c])
                    mc.metric(f"Δ {c} (calibrated − raw)", f"{d:+.4f}",
                              delta="calibration worsened" if d > 0 else "calibration improved",
                              delta_color="inverse")
        except Exception:  # noqa: BLE001
            st.caption("Calibrated-vs-raw delta unavailable (could not locate both rows in model_comparison.csv).")
    else:
        st.info("`results/model_comparison.csv` not found. Run `python -m src.train_evaluate`.")

    with st.expander("Calibration method cross-check", expanded=audit["mismatch"]):
        rows = [{"Source": k, "Method": v or "n/a"} for k, v in audit["sources"].items()]
        show_df(pd.DataFrame(rows))
        if audit["mismatch"]:
            st.error("Sources disagree. Re-run `python -m src.train_evaluate` then `python -m src.scoring_fairness` "
                     "so every artifact comes from the same run.")
        elif audit["unverified"]:
            st.warning("Fewer than two independent sources available; agreement cannot be established.")
        else:
            st.success("All available sources agree.")

    c1, c2 = st.columns(2)
    for col, path, cap in (
        (c1, ROC_PR_PLOT_PATH, "ROC and precision-recall curves"),
        (c2, CALIBRATION_PLOT_PATH, "Reliability diagram and predicted PD distribution"),
    ):
        with col:
            if path.exists():
                st.image(str(path), caption=cap)
            else:
                st.info(f"{path.name} not found.")

    bv = _read_csv(BAND_VALIDATION_PATH)
    with st.expander("Risk-band validation table"):
        if bv is None:
            st.info("`results/score_bands_validation.csv` not found. Run `python -m src.scoring_fairness`.")
        else:
            bv = _ensure_cols(bv, ["Band", "Loans"])
            show_df(styled(bv, pct=[c for c in bv.columns if "Rate" in c or "PD" in c and "Range" not in c
                                    or "CI" in c or c in ("% of Loans", "Gap (Pred - Obs)")],
                           integer=[c for c in ("Loans", "Defaults") if c in bv.columns]))
            zero = bv[pd.to_numeric(bv["Loans"], errors="coerce").fillna(0) == 0]
            zero = zero[zero["Band"].astype(str).isin(BAND_NAMES)]
            if len(zero):
                st.caption("Bands with 0 loans (rates undefined): " + ", ".join(zero["Band"].astype(str)))

    top = art.get("top_lgbm_features", [])
    if top:
        st.subheader("Global feature importance (LightGBM gain)")
        imp = pd.DataFrame(top)
        if {"feature", "gain_share"} <= set(imp.columns):
            imp = imp.head(12).iloc[::-1]
            p = pal()
            fig, ax = plt.subplots(figsize=(7.5, 4), dpi=130)
            _style_ax(fig, ax, p, grid_axis="x")
            ax.barh(imp["feature"], pd.to_numeric(imp["gain_share"], errors="coerce").fillna(0) * 100,
                    color=p["steel"], height=0.65)
            ax.set_xlabel("Share of total gain (%)")
            fig.tight_layout()
            show_fig(fig)
        else:
            st.info("Feature-importance records are missing 'feature' / 'gain_share' keys.")


_FAIR_COLS = ["attribute", "group", "n", "observed_default_rate", "mean_pred_pd", "approval_rate", "fpr",
              "fnr", "di_ratio", "fpr_ratio", "assessment"]
_FAIR_PCT = ["observed_default_rate", "mean_pred_pd", "approval_rate", "fpr", "fnr"]
_FAIR_DEC2 = ["di_ratio", "fpr_ratio"]


def tab_fairness(assets: dict) -> None:
    spec = assets["spec"]
    art = assets["art"]
    st.subheader("Fairness / disparate-impact audit")
    st.caption(
        f"Decision rule: decline if calibrated PD ≥ {float(spec.get('approval_threshold', 0.25)):.0%}. "
        "FPR = share of good borrowers wrongly declined; DI ratio = approval rate vs. best-approved group "
        "(four-fifths rule)."
    )
    if FAIRNESS_PLOT_PATH.exists():
        st.image(str(FAIRNESS_PLOT_PATH), caption="Score-band validation and fairness dashboard")
    else:
        st.info("`score_bands_fairness.png` not found. Run `python -m src.scoring_fairness`.")

    fm = _read_csv(FAIRNESS_METRICS_PATH)
    if fm is None or fm.empty:
        st.info("`results/fairness_metrics.csv` not found or empty. Run `python -m src.scoring_fairness`.")
    else:
        fm = _ensure_cols(fm, _FAIR_COLS + ["eligible"])
        for c in ["n"] + _FAIR_PCT + _FAIR_DEC2:
            fm[c] = pd.to_numeric(fm[c], errors="coerce")
        fm["assessment"] = fm["assessment"].fillna("").astype(str)
        fm["attribute"] = fm["attribute"].astype(str)
        elig = fm["eligible"].map(_as_bool) if fm["eligible"].notna().any() else fm["n"].fillna(0) > 0
        flagged_mask = fm["assessment"].str.startswith("REVIEW")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Groups audited", f"{len(fm):,}")
        k2.metric("Eligible (sufficient n)", f"{int(elig.sum()):,}")
        k3.metric("Flagged for review", f"{int(flagged_mask.sum()):,}")
        di_min = fm.loc[elig, "di_ratio"].min() if elig.any() else np.nan
        fr_max = fm.loc[elig, "fpr_ratio"].max() if elig.any() else np.nan
        k4.metric("Min DI · max FPR ratio",
                  f"{di_min:.2f} · {fr_max:.2f}" if np.isfinite(di_min) and np.isfinite(fr_max) else "n/a")

        if "home_ownership" in set(art.get("unavailable_model_features", [])):
            st.info("Home-ownership fairness analysis is unavailable: the source field is missing.")
        else:
            ho = fm[fm["attribute"] == "home_ownership"]
            st.markdown("**home_ownership**")
            if ho.empty:
                st.info("No home_ownership rows in fairness_metrics.csv.")
            else:
                show_df(styled(ho[_FAIR_COLS], pct=_FAIR_PCT, dec2=_FAIR_DEC2, integer=["n"]))

        st.markdown("**Flagged groups (all attributes)**")
        flagged = fm[flagged_mask]
        if flagged.empty:
            st.success("No eligible group was flagged.")
        else:
            cols = ["attribute", "group", "n", "approval_rate", "fpr", "di_ratio", "fpr_ratio", "assessment"]
            show_df(styled(flagged[cols], pct=["approval_rate", "fpr"], dec2=_FAIR_DEC2, integer=["n"]))

        if "addr_state" not in set(art.get("available_audit_columns", [])):
            st.info("State-based fairness analysis is unavailable: the source dataset has no state field.")
        else:
            with st.expander("addr_state details"):
                stt = fm[fm["attribute"] == "addr_state"].sort_values("n", ascending=False)
                if stt.empty:
                    st.info("No addr_state rows in fairness_metrics.csv.")
                else:
                    show_df(styled(stt[_FAIR_COLS], pct=_FAIR_PCT, dec2=_FAIR_DEC2, integer=["n"]))
            st.caption("`addr_state` is used strictly for post-hoc fairness auditing and is excluded from "
                       "model training features.")

    with st.expander("Leakage audit (results/leakage_audit.txt)"):
        try:
            if LEAKAGE_AUDIT_PATH.exists():
                st.code(LEAKAGE_AUDIT_PATH.read_text(encoding="utf-8", errors="replace"), language="text")
            else:
                st.info("`results/leakage_audit.txt` not found. Run `python -m src.data_prep`.")
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Could not read leakage audit: {exc}")


def tab_eda(assets: dict) -> None:
    st.subheader("Exploratory data analysis")
    art = assets["art"]
    st.caption(
        f"Source file: {art.get('source_file', 'unknown')} · "
        f"Source URL: {art.get('source_url') or 'not recorded'}"
    )
    if EDA_OVERVIEW_PATH.exists():
        st.image(str(EDA_OVERVIEW_PATH), caption="Resolved loan outcomes and issue-year default rate")
    else:
        st.info("EDA plot is not available. Run `python -m src.pipeline` to generate it.")
    summary = _read_csv(EDA_SUMMARY_PATH)
    if summary is None or summary.empty:
        st.info("EDA summary is not available yet.")
    else:
        show_df(summary)
    unavailable = art.get("unavailable_model_features", [])
    if unavailable:
        st.warning(
            "Unavailable model inputs (kept missing, not fabricated): "
            + ", ".join(FEATURE_LABELS.get(name, name) for name in unavailable)
        )


def main() -> None:
    assets = require_artifacts()
    inject_css(pal())
    st.title("Peer-to-Peer Lending Default Risk & Credit Scoring")
    st.caption(
        "Calibrated LightGBM default probability · risk score bands A–E · "
        "TreeSHAP borrower risk drivers · fairness governance audit."
    )
    inputs, overrides = sidebar_inputs(assets["art"])
    try:
        sc = compute_score(assets, inputs, overrides)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Scoring failed: {exc}")
        st.caption("Check that models/*.joblib and training_artifacts.json come from the same training run.")
        st.stop()
    audit = build_audit(assets, sc)

    render_dossier(assets, sc, audit)
    render_audit_strip(assets, sc, audit)

    t1, t2, t3, t4 = st.tabs([
        "Borrower Risk Scoring",
        "Model & Calibration Validation",
        "Fairness & Governance Audit",
        "Exploratory Data Analysis",
    ])
    with t1:
        tab_score(assets, inputs, overrides, sc, audit)
    with t2:
        tab_performance(assets, audit)
    with t3:
        tab_fairness(assets)
    with t4:
        tab_eda(assets)


if __name__ == "__main__":
    main()
