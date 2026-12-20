"""
streamlit_app.py
================
Interactive credit-scoring dashboard for the
"Peer-to-Peer Lending Default Risk & Credit Scoring Pipeline".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
DEFAULT_SOURCE_URL = "https://www.kaggle.com/datasets/wordsforthewise/lending-club"

st.set_page_config(
    page_title="P2P Credit Risk Scoring · Governance Suite",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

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
USER_ENTERED = {
    "loan_amnt", "term_months", "int_rate", "annual_inc", "dti", "fico_avg",
    "purpose", "home_ownership",
}
DERIVED = {"installment", "loan_to_income", "payment_to_income"}
SWEEP_VARIABLES: Dict[str, str] = {
    "fico_avg": "FICO score",
    "dti": "Debt-to-income (DTI, %)",
    "int_rate": "Interest rate (%)",
    "annual_inc": "Annual income ($)",
    "loan_amnt": "Loan amount ($)",
}


def inject_french_fintech_theme() -> None:
    st.markdown(
        """
        <style>
        .stApp { background-color: #f6f8fb; color: #0f172a; }
        section[data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 1px solid #e2e8f0;
        }
        .hero-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-left: 4px solid #1e3a5f;
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 14px;
        }
        .hero-kicker {
            font-size: 0.75rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #475569;
            font-weight: 600;
        }
        .hero-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0f172a;
            margin: 2px 0 4px 0;
        }
        .band-card {
            padding: 16px 20px;
            border-radius: 12px;
            border: 1px solid rgba(15, 23, 42, 0.08);
        }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 14px 16px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def _read_csv(path: Path) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(path) if path.exists() else None
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading models and artifacts...")
def load_assets(_key: Tuple[float, ...]) -> dict:
    cal = joblib.load(LGBM_CAL_MODEL_PATH)
    raw = joblib.load(LGBM_RAW_MODEL_PATH)
    art = json.loads(ARTIFACTS_PATH.read_text(encoding="utf-8"))

    if RISK_BANDS_JSON_PATH.exists():
        spec = json.loads(RISK_BANDS_JSON_PATH.read_text(encoding="utf-8"))
    else:
        spec = {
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
            "approval_threshold": DEFAULT_APPROVAL_THRESHOLD,
            "probability_column": "prob_lgbm_cal",
            "calibration_method": art.get("calibration", {}).get("method", "unknown"),
        }
    return {"cal": cal, "raw": raw, "art": art, "spec": spec}


def require_artifacts() -> dict:
    missing = [p for p in (LGBM_CAL_MODEL_PATH, LGBM_RAW_MODEL_PATH, ARTIFACTS_PATH) if not p.exists()]
    if missing:
        st.title("P2P Credit Risk Scoring")
        st.error("Model artifacts not found. Run the pipeline first:")
        st.code(
            "python -m src.data_prep\n"
            "python -m src.train_evaluate\n"
            "python -m src.scoring_fairness\n"
            "streamlit run app/streamlit_app.py",
            language="bash",
        )
        st.stop()
    key = tuple(
        _mtime(p)
        for p in (LGBM_CAL_MODEL_PATH, LGBM_RAW_MODEL_PATH, ARTIFACTS_PATH, RISK_BANDS_JSON_PATH)
    )
    return load_assets(key)


def build_feature_frame(art: dict, inputs: Dict[str, object]) -> pd.DataFrame:
    cols: List[str] = art.get("feature_names_raw", MODEL_FEATURES)
    row = dict(art["numeric_defaults"])
    row.update(art["categorical_defaults"])
    row.update(inputs)
    row["installment"] = float(
        compute_installment(row["loan_amnt"], row["int_rate"], row["term_months"])
    )
    df = pd.DataFrame([row])
    df = add_ratio_features(df)
    for feature in art.get("unavailable_model_features", []):
        if feature in df.columns:
            df[feature] = np.nan
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    return df[cols]


def predict_pd(model, X: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict_proba(X)[:, 1], 0.0, 1.0)


def assign_band(pd_value: float, spec: dict) -> dict:
    edges = spec["edges"]
    idx = int(np.digitize([pd_value], np.asarray(edges[1:-1], dtype=float), right=False)[0])
    idx = min(max(idx, 0), len(spec["bands"]) - 1)
    return spec["bands"][idx]


def _text_color(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#0f172a" if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else "#ffffff"


def plot_band_ladder(pd_value: float, spec: dict):
    max_axis = float(np.clip(np.ceil(max(pd_value, 0.50) * 10) / 10, 0.50, 1.0))
    fig, ax = plt.subplots(figsize=(9.0, 1.65), dpi=140)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    for b in spec["bands"]:
        lo = float(b["pd_lower"])
        hi = min(float(b["pd_upper"]), max_axis)
        if hi <= lo:
            continue
        ax.barh(0, hi - lo, left=lo, color=b["color"], edgecolor="#ffffff", linewidth=1.5, height=0.58)
        ax.text(
            (lo + hi) / 2, 0, b["band"],
            ha="center", va="center", fontsize=10.5, fontweight="bold",
            color=_text_color(b["color"]),
        )

    x = min(pd_value, max_axis)
    ax.plot([x], [0.40], marker="v", color="#0f172a", markersize=11, clip_on=False)
    ax.text(x, 0.60, f"{pd_value:.1%}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0f172a")

    ticks = [t for t in spec["edges"][:-1] if t < max_axis] + [max_axis]
    labels = [f"{t:.0%}" for t in ticks[:-1]] + [f"{max_axis:.0%}+"]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=8.5, color="#334155")
    ax.set_xlim(0, max_axis)
    ax.set_ylim(-0.42, 0.95)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Calibrated probability of default", fontsize=8.5, color="#475569")
    fig.tight_layout()
    return fig


def _map_to_raw_feature(name: str, numeric: List[str], categorical: List[str]) -> str:
    if name in numeric:
        return name
    for cat in categorical:
        if name.startswith(cat + "_"):
            return cat
    return name


def compute_drivers(raw_pipe, art: dict, X: pd.DataFrame, overrides: set) -> Tuple[pd.DataFrame, float]:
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
    out = out.reindex(out["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)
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
    labels = [f"{FEATURE_LABELS.get(f, f)} ({fmt_value(f, v)})" for f, v in zip(top["feature"], top["value"])]
    colors = ["#b91c1c" if c > 0 else "#15803d" for c in top["contribution"]]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(top) + 1.1), dpi=135)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.barh(range(len(top)), top["contribution"], color=colors, alpha=0.9)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(labels, fontsize=8.3, color="#0f172a")
    ax.axvline(0, color="#334155", linewidth=1)
    ax.set_xlabel("Log-odds contribution (right = higher risk, left = lower risk)", fontsize=8.5, color="#475569")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    return fig


def _clamp_default(art: dict, feat: str, lo: float, hi: float, step: float = 1.0) -> float:
    v = float(art["numeric_defaults"].get(feat, (lo + hi) / 2))
    v = min(max(v, lo), hi)
    return round(v / step) * step if step else v


def sidebar_inputs(art: dict) -> Tuple[Dict[str, object], set]:
    st.sidebar.header("Borrower dossier")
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
    with st.sidebar.expander("Advanced credit-file parameters"):
        if st.checkbox("Override optional bureau fields", value=False):
            ver_opts = opts.get("verification_status", ["Not Verified"])
            ver_def = art["categorical_defaults"].get("verification_status", ver_opts[0])
            inputs["verification_status"] = st.selectbox(
                "Income verification", ver_opts,
                index=ver_opts.index(ver_def) if ver_def in ver_opts else 0,
            )
            inputs["emp_length_years"] = float(st.slider(
                "Employment length (yrs)", 0, 10, int(_clamp_default(art, "emp_length_years", 0, 10)),
            ))
            inputs["revol_util"] = float(st.slider(
                "Revolving utilisation (%)", 0, 150, int(_clamp_default(art, "revol_util", 0, 150)),
            ))
            inputs["pub_rec"] = float(st.slider(
                "Public records", 0, 5, int(_clamp_default(art, "pub_rec", 0, 5)),
            ))
            inputs["open_acc"] = float(st.slider(
                "Open credit lines", 2, 40, int(_clamp_default(art, "open_acc", 2, 40)),
            ))
            inputs["mort_acc"] = float(st.slider(
                "Mortgage accounts", 0, 10, int(_clamp_default(art, "mort_acc", 0, 10)),
            ))
            overrides = {"verification_status", "emp_length_years", "revol_util", "pub_rec", "open_acc", "mort_acc"}
    return inputs, overrides


def tab_score(assets: dict, inputs: Dict[str, object], overrides: set) -> None:
    art, spec = assets["art"], assets["spec"]
    X = build_feature_frame(art, inputs)
    pd_cal = float(predict_pd(assets["cal"], X)[0])
    pd_raw = float(predict_pd(assets["raw"], X)[0])
    band = assign_band(pd_cal, spec)
    base_rate = float(art["splits"]["test_default_rate"])
    approve_thr = float(spec.get("approval_threshold", DEFAULT_APPROVAL_THRESHOLD))
    approved = pd_cal < approve_thr

    c1, c2, c3 = st.columns([1.1, 1.4, 1.2])
    with c1:
        st.metric(
            "Predicted default probability",
            f"{pd_cal:.1%}",
            delta=f"{pd_cal / max(base_rate, 1e-6):.2f}x portfolio avg ({base_rate:.1%})",
            delta_color="off",
        )
        st.caption(f"Calibrated LightGBM ({spec.get('calibration_method', 'calibrated')}) · Raw: {pd_raw:.1%}")
    with c2:
        color = band["color"]
        st.markdown(
            f"<div class='band-card' style='background:{color};color:{_text_color(color)};'>"
            f"<div style='font-size:0.78rem;text-transform:uppercase;letter-spacing:0.06em;'>Risk Band</div>"
            f"<div style='font-size:1.55rem;font-weight:700;'>Band {band['band']} · {band['label']}</div>"
            f"<div style='font-size:0.85rem;'>PD range {band['range_text']}</div></div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.metric(
            "Indicative governance signal",
            "Approve" if approved else "Decline",
            delta=f"policy: decline if PD ≥ {approve_thr:.0%}",
            delta_color="off",
        )
        st.caption("Diagnostic rule only — not an automated credit decision.")

    st.pyplot(plot_band_ladder(pd_cal, spec), clear_figure=True)

    st.subheader("Key risk drivers (TreeSHAP)")
    try:
        drivers, bias = compute_drivers(assets["raw"], art, X, overrides)
    except Exception as exc:
        st.warning(f"Could not compute risk drivers: {exc}")
        drivers = None

    if drivers is not None:
        left, right = st.columns([1.2, 1])
        with left:
            st.pyplot(plot_drivers(drivers, top_n=8), clear_figure=True)
        with right:
            raising = drivers[drivers["contribution"] > 0].sort_values("contribution", ascending=False).head(4)
            lowering = drivers[drivers["contribution"] < 0].sort_values("contribution", ascending=True).head(4)
            st.markdown("**Raising risk**")
            for _, r in raising.iterrows():
                st.markdown(
                    f"- **{FEATURE_LABELS.get(r['feature'], r['feature'])}** "
                    f"({fmt_value(r['feature'], r['value'])}) · ×{np.exp(r['contribution']):.2f}"
                )
            st.markdown("**Lowering risk**")
            for _, r in lowering.iterrows():
                st.markdown(
                    f"- **{FEATURE_LABELS.get(r['feature'], r['feature'])}** "
                    f"({fmt_value(r['feature'], r['value'])}) · ×{np.exp(r['contribution']):.2f}"
                )
        st.caption(f"Baseline PD ≈ {1 / (1 + np.exp(-bias)):.1%}. Unspecified bureau features remain at training medians/modes.")

    val = _read_csv(BAND_VALIDATION_PATH)
    if val is not None and {"Band", "Observed Default Rate", "Loans", "Mean Predicted PD"} <= set(val.columns):
        st.subheader("Risk band reference (temporal test set)")
        v = val[val["Band"].isin(BAND_NAMES)].set_index("Band")
        tbl = pd.DataFrame(
            [{"Band": b["band"], "Risk label": b["label"], "PD range": b["range_text"]} for b in spec["bands"]]
        )
        total_loans = max(float(v["Loans"].sum()), 1.0)
        tbl["Share"] = tbl["Band"].map(lambda b: f"{v.loc[b, 'Loans'] / total_loans:.1%}" if b in v.index else "-")
        tbl["Mean PD"] = tbl["Band"].map(
            lambda b: f"{v.loc[b, 'Mean Predicted PD']:.1%}" if b in v.index and pd.notna(v.loc[b, 'Mean Predicted PD']) else "-"
        )
        tbl["Observed"] = tbl["Band"].map(
            lambda b: f"{v.loc[b, 'Observed Default Rate']:.1%}" if b in v.index and pd.notna(v.loc[b, 'Observed Default Rate']) else "-"
        )
        st.dataframe(tbl, hide_index=True, use_container_width=True)

    with st.expander("What-if sensitivity"):
        available_sweep = [k for k in SWEEP_VARIABLES if k in X.columns and pd.notna(X.iloc[0][k])]
        var = st.selectbox("Vary", available_sweep, format_func=lambda k: SWEEP_VARIABLES[k])
        q = art.get("numeric_quantiles", {}).get(var, {})
        base_val = float(X.iloc[0][var])
        lo = float(q.get("p05", base_val * 0.5))
        hi = float(q.get("p95", base_val * 1.5))
        grid = np.linspace(lo, hi, 25)
        frames = []
        for g in grid:
            tmp = dict(inputs)
            tmp[var] = float(g)
            frames.append(build_feature_frame(art, tmp))
        probs = predict_pd(assets["cal"], pd.concat(frames, ignore_index=True))
        fig, ax = plt.subplots(figsize=(7.5, 3.0), dpi=135)
        ax.plot(grid, probs, color="#1e3a5f", linewidth=2)
        ax.scatter([base_val], [pd_cal], color="#b91c1c", zorder=5, label="Current borrower")
        ax.set_xlabel(SWEEP_VARIABLES[var])
        ax.set_ylabel("Calibrated PD")
        ax.legend(fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)


def tab_performance(assets: dict) -> None:
    art = assets["art"]
    comp = _read_csv(MODEL_COMPARISON_PATH)
    if comp is not None:
        st.dataframe(comp, hide_index=True, use_container_width=True)
    else:
        st.info("`results/model_comparison.csv` not found.")
    c1, c2 = st.columns(2)
    for col, path, cap in (
        (c1, ROC_PR_PLOT_PATH, "ROC & PR curves"),
        (c2, CALIBRATION_PLOT_PATH, "Calibration curve"),
    ):
        with col:
            if path.exists():
                st.image(str(path), caption=cap)


def tab_fairness(assets: dict) -> None:
    if FAIRNESS_PLOT_PATH.exists():
        st.image(str(FAIRNESS_PLOT_PATH), caption="Score bands & fairness diagnostic")
    fm = _read_csv(FAIRNESS_METRICS_PATH)
    if fm is not None:
        st.dataframe(fm.head(50), hide_index=True, use_container_width=True)


def tab_eda(assets: dict) -> None:
    art = assets["art"]
    st.caption(f"Source URL: {art.get('source_url') or DEFAULT_SOURCE_URL}")
    if EDA_OVERVIEW_PATH.exists():
        st.image(str(EDA_OVERVIEW_PATH), caption="Loan outcomes & default rate by vintage")
    summary = _read_csv(EDA_SUMMARY_PATH)
    if summary is not None:
        st.dataframe(summary, hide_index=True, use_container_width=True)


def main() -> None:
    inject_french_fintech_theme()
    assets = require_artifacts()
    source_url = assets["art"].get("source_url") or DEFAULT_SOURCE_URL

    st.markdown(
        f"""
        <div class='hero-card'>
            <div class='hero-kicker'>Crédit &amp; Risque · Gouvernance Modèle · Non-Production</div>
            <div class='hero-title'>Peer-to-Peer Lending Default Risk &amp; Credit Scoring</div>
            <div style='color:#475569;font-size:0.9rem;'>
                Source: <a href='{source_url}' target='_blank'>{source_url}</a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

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
