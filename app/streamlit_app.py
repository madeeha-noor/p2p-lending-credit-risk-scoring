"""
streamlit_app.py
================
Interactive credit-scoring dashboard for the
"Peer-to-Peer Lending Default Risk & Credit Scoring Pipeline".

The app loads the artifacts written by the earlier pipeline stages:

  models/lgbm_calibrated.joblib      (src/train_evaluate.py)  calibrated LightGBM -> headline PD
  models/lgbm_raw_pipeline.joblib    (src/train_evaluate.py)  raw LightGBM pipeline -> risk drivers (SHAP)
  models/training_artifacts.json     (src/train_evaluate.py)  feature defaults, quantiles, metrics
  models/risk_bands.json             (src/scoring_fairness.py) band edges, labels, approval threshold
  results/*.csv, results/*.png       (both stages)             validation tables and figures

Run from the project root:

    python -m src.data_prep
    python -m src.train_evaluate
    python -m src.scoring_fairness
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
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

st.set_page_config(
    page_title="P2P Credit Risk Scoring",
    page_icon="🏦",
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


# --------------------------------------------------------------------------- #
# Asset loading (cached; refreshed automatically when artifacts are re-trained)
# --------------------------------------------------------------------------- #
def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def _read_csv(path: Path) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(path) if path.exists() else None
    except Exception:  # noqa: BLE001 - optional display asset
        return None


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
        st.title("🏦 P2P Credit Risk Scoring")
        st.error("Model artifacts not found. Run the pipeline first (from the project root):")
        st.code(
            "python -m src.data_prep\n"
            "python -m src.train_evaluate\n"
            "python -m src.scoring_fairness\n"
            "streamlit run app/streamlit_app.py",
            language="bash",
        )
        st.caption("Missing: " + ", ".join(str(p.relative_to(PROJECT_ROOT)) for p in missing))
        st.stop()
    key = tuple(_mtime(p) for p in (LGBM_CAL_MODEL_PATH, LGBM_RAW_MODEL_PATH, ARTIFACTS_PATH,
                                    RISK_BANDS_JSON_PATH))
    return load_assets(key)


# --------------------------------------------------------------------------- #
# Feature construction (mirrors src/data_prep.py logic)
# --------------------------------------------------------------------------- #
def build_feature_frame(art: dict, inputs: Dict[str, object]) -> pd.DataFrame:
    """One-row frame in the exact training feature order; unspecified features = training median/mode."""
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
    return spec["bands"][idx]


def _text_color(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#111111" if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else "#ffffff"


def plot_band_ladder(pd_value: float, spec: dict, max_axis: float = 0.50):
    fig, ax = plt.subplots(figsize=(8.5, 1.5), dpi=130)
    for b in spec["bands"]:
        lo, hi = b["pd_lower"], min(b["pd_upper"], max_axis)
        ax.barh(0, hi - lo, left=lo, color=b["color"], edgecolor="white", height=0.6)
        ax.text((lo + hi) / 2, 0, b["band"], ha="center", va="center", fontsize=11,
                fontweight="bold", color=_text_color(b["color"]))
    x = min(pd_value, max_axis)
    ax.plot([x], [0.42], marker="v", color="black", markersize=12, clip_on=False)
    ax.text(x, 0.62, f"{pd_value:.1%}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ticks = list(spec["edges"][:-1]) + [max_axis]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.0%}" for t in ticks[:-1]] + [f"{max_axis:.0%}+"], fontsize=8.5)
    ax.set_xlim(0, max_axis)
    ax.set_ylim(-0.4, 0.95)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Calibrated probability of default", fontsize=8.5)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Risk drivers (LightGBM native SHAP values on the raw pipeline)
# --------------------------------------------------------------------------- #
def _map_to_raw_feature(name: str, numeric: List[str], categorical: List[str]) -> str:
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

    Xt = pre.transform(X)
    names = pre.get_feature_names_out().tolist()
    contrib = np.asarray(clf.booster_.predict(Xt, pred_contrib=True))[0]
    bias, contrib = float(contrib[-1]), contrib[:-1]

    agg: Dict[str, float] = {}
    for n, c in zip(names, contrib):
        f = _map_to_raw_feature(n, numeric, categorical)
        agg[f] = agg.get(f, 0.0) + float(c)

    rows = []
    for f, c in agg.items():
        if f in USER_ENTERED:
            src = "You entered"
        elif f in DERIVED:
            src = "Derived from inputs"
        elif f in overrides:
            src = "You entered (advanced)"
        else:
            src = "Assumed (training median/mode)"
        rows.append({"feature": f, "value": X.iloc[0][f], "source": src, "contribution": c})
    out = pd.DataFrame(rows)
    out["abs"] = out["contribution"].abs()
    out = out.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)
    return out, bias


def fmt_value(feature: str, v) -> str:
    if feature in CATEGORICAL_FEATURES:
        return str(v)
    if pd.isna(v):
        return "n/a"
    if feature in ("loan_to_income", "payment_to_income"):
        return f"{v:.1%}"
    if feature in ("loan_amnt", "annual_inc", "installment", "revol_bal"):
        return f"${v:,.0f}"
    if feature in ("int_rate", "dti", "revol_util"):
        return f"{v:.1f}%"
    return f"{v:,.1f}"


def plot_drivers(drivers: pd.DataFrame, top_n: int = 8):
    top = drivers.head(top_n).iloc[::-1]
    labels = [f"{FEATURE_LABELS.get(f, f)}\n= {fmt_value(f, v)}" for f, v in zip(top["feature"], top["value"])]
    colors = ["#c0392b" if c > 0 else "#2e7d32" for c in top["contribution"]]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(top) + 1.2), dpi=130)
    ax.barh(range(len(top)), top["contribution"], color=colors, alpha=0.9)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(labels, fontsize=8.3)
    ax.axvline(0, color="#333333", linewidth=1)
    ax.set_xlabel("Contribution to default log-odds  (right = raises risk, left = lowers risk)", fontsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Sidebar inputs
# --------------------------------------------------------------------------- #
def _clamp_default(art: dict, feat: str, lo: float, hi: float, step: float = 1.0) -> float:
    v = float(art["numeric_defaults"].get(feat, (lo + hi) / 2))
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
# Tabs
# --------------------------------------------------------------------------- #
def out_of_range_notes(art: dict, X: pd.DataFrame) -> List[str]:
    notes = []
    for f in ["loan_amnt", "int_rate", "annual_inc", "dti", "fico_avg", "installment",
              "loan_to_income", "payment_to_income"]:
        q = art.get("numeric_quantiles", {}).get(f)
        if not q:
            continue
        v = float(X.iloc[0][f])
        if v < q["p05"] or v > q["p95"]:
            notes.append(f"{FEATURE_LABELS[f]} = {fmt_value(f, v)} is outside the central 90% of the "
                         f"training population ({fmt_value(f, q['p05'])} to {fmt_value(f, q['p95'])}).")
    return notes


def tab_score(assets: dict, inputs: Dict[str, object], overrides: set) -> None:
    art, spec = assets["art"], assets["spec"]
    unavailable = art.get("unavailable_model_features", [])
    if unavailable:
        st.warning(
            "This dataset does not contain these model inputs: "
            + ", ".join(FEATURE_LABELS.get(name, name) for name in unavailable)
            + ". They remain missing; the model does not invent values for them."
        )
    X = build_feature_frame(art, inputs)
    pd_cal = float(predict_pd(assets["cal"], X)[0])
    pd_raw = float(predict_pd(assets["raw"], X)[0])
    band = assign_band(pd_cal, spec)
    base_rate = float(art["splits"]["test_default_rate"])
    approve_thr = float(spec.get("approval_threshold", DEFAULT_APPROVAL_THRESHOLD))
    approved = pd_cal < approve_thr

    c1, c2, c3 = st.columns([1.1, 1.4, 1.2])
    with c1:
        st.metric("Predicted default probability", f"{pd_cal:.1%}",
                  delta=f"{pd_cal / base_rate:.2f}x portfolio average ({base_rate:.1%})",
                  delta_color="off")
        st.caption(f"Calibrated LightGBM ({spec.get('calibration_method', 'unknown')}). "
                   f"Uncalibrated LightGBM: {pd_raw:.1%}.")
    with c2:
        color = band["color"]
        st.markdown(
            f"<div style='background:{color};color:{_text_color(color)};padding:14px 18px;"
            f"border-radius:10px;'><div style='font-size:0.85rem;opacity:0.9;'>Credit risk band</div>"
            f"<div style='font-size:1.7rem;font-weight:700;'>Band {band['band']} · {band['label']}</div>"
            f"<div style='font-size:0.85rem;'>PD range {band['range_text']}</div></div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.metric("Suggested decision", "Approve" if approved else "Decline",
                  delta=f"policy: decline if PD ≥ {approve_thr:.0%}", delta_color="off")
        st.caption("Illustrative rule from the fairness audit, not a lending decision.")

    st.pyplot(plot_band_ladder(pd_cal, spec), clear_figure=True)

    st.subheader("Key risk drivers")
    try:
        drivers, bias = compute_drivers(assets["raw"], art, X, overrides)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not compute risk drivers: {exc}")
        drivers = None

    if drivers is not None:
        left, right = st.columns([1.15, 1])
        with left:
            st.pyplot(plot_drivers(drivers, top_n=8), clear_figure=True)
        with right:
            raising = drivers[drivers["contribution"] > 0].head(4)
            lowering = drivers[drivers["contribution"] < 0].head(4)
            st.markdown("**Raising risk**")
            if raising.empty:
                st.caption("None.")
            for _, r in raising.iterrows():
                st.markdown(f"- 🔺 **{FEATURE_LABELS.get(r['feature'], r['feature'])}** "
                            f"({fmt_value(r['feature'], r['value'])}) · odds ×{np.exp(r['contribution']):.2f} "
                            f"· _{r['source']}_")
            st.markdown("**Lowering risk**")
            if lowering.empty:
                st.caption("None.")
            for _, r in lowering.iterrows():
                st.markdown(f"- 🔻 **{FEATURE_LABELS.get(r['feature'], r['feature'])}** "
                            f"({fmt_value(r['feature'], r['value'])}) · odds ×{np.exp(r['contribution']):.2f} "
                            f"· _{r['source']}_")
        with st.expander("All feature contributions"):
            show = drivers.copy()
            show["Feature"] = show["feature"].map(lambda f: FEATURE_LABELS.get(f, f))
            show["Value"] = [fmt_value(f, v) for f, v in zip(show["feature"], show["value"])]
            show["Log-odds impact"] = show["contribution"].round(4)
            show["Odds multiplier"] = np.exp(show["contribution"]).round(3)
            st.dataframe(show[["Feature", "Value", "source", "Log-odds impact", "Odds multiplier"]]
                         .rename(columns={"source": "Source"}), hide_index=True)
        st.caption(
            "Drivers are TreeSHAP contributions (log-odds) from the raw LightGBM pipeline, relative to its "
            f"average training prediction (baseline PD ≈ {1 / (1 + np.exp(-bias)):.1%}). The calibrated "
            "probability is a monotone recalibration of the same score, so the ranking of drivers carries over. "
            "Features not entered are held at training medians/modes."
        )

    notes = out_of_range_notes(art, X)
    if notes:
        with st.expander(f"⚠️ {len(notes)} input(s) unusual relative to the training population"):
            for n in notes:
                st.write("• " + n)

    st.subheader("Risk band reference (temporal test set)")
    val = _read_csv(BAND_VALIDATION_PATH)
    tbl = pd.DataFrame(
        [{"Band": b["band"], "Risk label": b["label"], "PD range": b["range_text"]} for b in spec["bands"]]
    )
    if val is not None and {"Band", "Observed Default Rate", "Loans", "Mean Predicted PD"} <= set(val.columns):
        v = val[val["Band"].isin(BAND_NAMES)].set_index("Band")
        tbl["Share of loans"] = tbl["Band"].map(lambda b: f"{v.loc[b, 'Loans'] / v['Loans'].sum():.1%}"
                                                if b in v.index else "-")
        tbl["Mean predicted PD"] = tbl["Band"].map(lambda b: f"{v.loc[b, 'Mean Predicted PD']:.1%}"
                                                   if b in v.index and pd.notna(v.loc[b, 'Mean Predicted PD']) else "-")
        tbl["Observed default rate"] = tbl["Band"].map(
            lambda b: f"{v.loc[b, 'Observed Default Rate']:.1%}"
            if b in v.index and pd.notna(v.loc[b, 'Observed Default Rate']) else "-")
    current = band["band"]

    def _hl(row):
        return ["background-color: #fff3cd; font-weight: 600" if row["Band"] == current else "" for _ in row]

    st.dataframe(tbl.style.apply(_hl, axis=1).hide(axis="index"))
    if val is None:
        st.caption("Run `python -m src.scoring_fairness` to add observed default rates per band.")

    with st.expander("What-if sensitivity: how does the PD change with one input?"):
        var = st.selectbox("Vary", list(SWEEP_VARIABLES), format_func=lambda k: SWEEP_VARIABLES[k])
        q = art["numeric_quantiles"].get(var, {})
        lo = float(q.get("p05", float(inputs[var]) * 0.5))
        hi = float(q.get("p95", float(inputs[var]) * 1.5))
        if var == "fico_avg":
            lo, hi = min(lo, 640.0), max(hi, 800.0)
        grid = np.linspace(lo, hi, 25)
        frames = []
        for g in grid:
            tmp = dict(inputs)
            tmp[var] = float(g)
            frames.append(build_feature_frame(art, tmp))
        probs = predict_pd(assets["cal"], pd.concat(frames, ignore_index=True))
        fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=130)
        for b in spec["bands"]:
            ax.axhspan(b["pd_lower"], min(b["pd_upper"], 1.0), color=b["color"], alpha=0.12)
        ax.plot(grid, probs, color="#1f4e79", linewidth=2)
        ax.scatter([float(inputs[var])], [pd_cal], color="black", zorder=5, label="Current borrower")
        ax.set_xlabel(SWEEP_VARIABLES[var])
        ax.set_ylabel("Calibrated PD")
        ax.set_ylim(0, max(0.40, float(probs.max()) * 1.1))
        ax.legend(fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
        st.caption("All other inputs held fixed (instalment and ratios recomputed). Shaded areas are risk bands.")


def tab_performance(assets: dict) -> None:
    art = assets["art"]
    s = art["splits"]
    st.subheader("Model comparison on the temporal test set")
    st.caption(
        f"Fit: {s['fit_date_range'][0]} → {s['fit_date_range'][1]} ({s['n_fit']:,} loans) · "
        f"Calibration: {s['cal_date_range'][0]} → {s['cal_date_range'][1]} ({s['n_cal']:,}) · "
        f"Test: {s['test_date_range'][0]} → {s['test_date_range'][1]} ({s['n_test']:,}, "
        f"default rate {s['test_default_rate']:.1%})"
    )
    comp = _read_csv(MODEL_COMPARISON_PATH)
    if comp is not None:
        st.dataframe(comp.style.format({c: "{:.4f}" for c in comp.columns if c != "Model"})
                     .hide(axis="index"))
    else:
        st.info("`results/model_comparison.csv` not found. Run `python -m src.train_evaluate`.")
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
    top = art.get("top_lgbm_features", [])
    if top:
        st.subheader("Global feature importance (LightGBM gain)")
        imp = pd.DataFrame(top).head(12).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7.5, 4), dpi=130)
        ax.barh(imp["feature"], imp["gain_share"] * 100, color="#3b6ea5")
        ax.set_xlabel("Share of total gain (%)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)


def tab_fairness(assets: dict) -> None:
    spec = assets["spec"]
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
    if fm is not None:
        ho = fm[fm["attribute"] == "home_ownership"]
        cols = ["group", "n", "observed_default_rate", "mean_pred_pd", "approval_rate", "fpr",
                "fnr", "di_ratio", "fpr_ratio", "assessment"]
        if "home_ownership" in set(assets["art"].get("unavailable_model_features", [])):
            st.info("Home-ownership fairness analysis is unavailable: the source field is missing.")
        else:
            st.markdown("**home_ownership**")
            st.dataframe(ho[cols].style.format(
                {"observed_default_rate": "{:.1%}", "mean_pred_pd": "{:.1%}", "approval_rate": "{:.1%}",
                 "fpr": "{:.1%}", "fnr": "{:.1%}", "di_ratio": "{:.2f}", "fpr_ratio": "{:.2f}", "n": "{:,}"},
                na_rep="-").hide(axis="index"))
        flagged = fm[fm["assessment"].astype(str).str.startswith("REVIEW")]
        st.markdown("**Flagged groups (all attributes)**")
        if flagged.empty:
            st.success("No eligible group was flagged.")
        else:
            st.dataframe(flagged[["attribute", "group", "n", "approval_rate", "fpr", "di_ratio",
                                  "fpr_ratio", "assessment"]].style.format(
                {"approval_rate": "{:.1%}", "fpr": "{:.1%}", "di_ratio": "{:.2f}",
                 "fpr_ratio": "{:.2f}", "n": "{:,}"}, na_rep="-").hide(axis="index"))
        if "addr_state" not in set(assets["art"].get("available_audit_columns", [])):
            st.info("State-based fairness analysis is unavailable: the source dataset has no state field.")
        else:
            with st.expander("addr_state details"):
                stt = fm[fm["attribute"] == "addr_state"].sort_values("n", ascending=False)
                st.dataframe(stt[cols].style.format(
                    {"observed_default_rate": "{:.1%}", "mean_pred_pd": "{:.1%}", "approval_rate": "{:.1%}",
                     "fpr": "{:.1%}", "fnr": "{:.1%}", "di_ratio": "{:.2f}", "fpr_ratio": "{:.2f}",
                     "n": "{:,}"}, na_rep="-").hide(axis="index"))
    
        if "addr_state" in set(assets["art"].get("available_audit_columns", [])):
            st.caption("`addr_state` is used strictly for post-hoc fairness auditing and is excluded from model training features.")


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
    if summary is None:
        st.info("EDA summary is not available yet.")
    else:
        st.dataframe(summary, hide_index=True, use_container_width=True)
    unavailable = art.get("unavailable_model_features", [])
    if unavailable:
        st.warning(
            "Unavailable model inputs (kept missing, not fabricated): "
            + ", ".join(FEATURE_LABELS.get(name, name) for name in unavailable)
        )


def main() -> None:
    assets = require_artifacts()
    st.title("🏦 Peer-to-Peer Lending Default Risk & Credit Scoring")
    st.caption(
        "Calibrated LightGBM default probability, risk score bands (A–E), "
        "TreeSHAP borrower risk drivers, and fairness governance audit."
    )
    if assets["art"].get("source_url"):
        st.caption(f"Dataset source: {assets['art']['source_url']}")
    else:
        st.warning("Dataset source URL has not been recorded; do not present this run as provenance-verified.")
    inputs, overrides = sidebar_inputs(assets["art"])
    t1, t2, t3, t4 = st.tabs([
        "Borrower Risk Scoring",
        "Model & Calibration Validation",
        "Fairness & Governance Audit",
        "Exploratory Data Analysis",
    ])
    with t1:
        tab_score(assets, inputs, overrides)
    with t2:
        tab_performance(assets)
    with t3:
        tab_fairness(assets)
    with t4:
        tab_eda(assets)


if __name__ == "__main__":
    main()

