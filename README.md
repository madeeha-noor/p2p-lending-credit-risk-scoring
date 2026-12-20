# p2p-lending-credit-risk-scoring
# Peer-to-Peer Lending Default Risk & Credit Scoring Pipeline

An end-to-end, modular and reproducible Big Data Analytics project that predicts
**loan default probability** on LendingClub-style P2P lending data, turns the
probabilities into **interpretable credit-risk bands**, audits the result for
**fairness / disparate impact**, and serves everything through an
**interactive Streamlit dashboard**.

> **Key design principles:** (1) zero-friction start (a realistic synthetic
> LendingClub-schema dataset is generated automatically if no real data is
> found), (2) strict leakage control, (3) time-aware validation,
> (4) *calibrated* probabilities (not just rankings), (5) fairness as a
> first-class evaluation step.

**Live Interactive Dashboard:** https://p2p-lending-credit-risk-scoring-tuxqenptt82ehctsjbijuh.streamlit.app/

---

## 1. Project Structure

```
p2p-credit-risk/
├── requirements.txt
├── README.md
├── data/
│   ├── raw/                  # put the real LendingClub CSV here (optional)
│   └── processed/            # train.parquet, test.parquet, metadata.json
├── src/
│   ├── data_prep.py          # chunked loading, synthetic generator, leakage drop, temporal split
│   ├── train_evaluate.py     # LogReg + LightGBM + calibration + metrics + plots
│   └── scoring_fairness.py   # risk bands + fairness / disparate-impact audit
├── app/
│   └── streamlit_app.py      # interactive scoring dashboard
├── models/                   # persisted pipelines (joblib)
└── results/                  # tables + figures + audit logs
```

| Module | Status |
|---|---|
| `src/data_prep.py` | Chunked CSV loading, leakage controls, missing-field reporting, temporal split |
| `src/eda.py`, `src/pipeline.py` | EDA outputs and one-command orchestration |
| `src/train_evaluate.py`, `src/scoring_fairness.py` | Model training/evaluation and risk-band/fairness reporting |
| `app/streamlit_app.py` | Interactive scoring, validation, fairness, and EDA tabs |

---

## 2. Quick Start

```bash
# 1) Create environment (Python 3.9+)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2) Put the public CSV in data/raw/, then run the full real-data pipeline.
# Replace the URL with the exact Kaggle dataset page used for your download.
python -m src.pipeline --csv-path data/raw/accepted_2007_to_2018Q4.csv.gz --source-url "<exact Kaggle page URL>"

# 3) Start the dashboard
streamlit run app/streamlit_app.py
```

**Always run commands from the project root** (the folder containing `src/`),
using `python -m src.<module>` so package imports resolve.

The pipeline defaults to a real CSV and fails if it cannot find one; synthetic data
must be explicitly requested with `python -m src.pipeline --source synthetic`.
Never present synthetic metrics as evaluation on public data. A real-data run is
provenance-verified only when its exact source URL is recorded in the artifacts.

---

## 3. Data & Big-Data Handling (`src/data_prep.py`)

### 3.1 Data sources

| Mode | How it is selected | Behaviour |
|---|---|---|
| **Real LendingClub CSV** | A file named `accepted_2007_to_2018Q4.csv[.gz]`, `lending_club_loan_two.csv`, `lending_club.csv`, `loan.csv` or `lending_club_loans.csv` in `data/raw/`; or `--csv-path`; or env var `LENDINGCLUB_CSV` | Streamed in chunks |
| **Synthetic fallback** | No real file found (or `--source synthetic`) | Generates **50,000 loans, issued 2012-01 → 2018-12**, in the LendingClub schema, writes `data/raw/lendingclub_synthetic.csv`, then loads it through the *same* chunked code path |

Place the dataset in `data/raw/` or pass its path with `--csv-path`. The loader
accepts both the wide `accepted_2007_to_2018Q4.csv[.gz]` schema and smaller
LendingClub extracts such as `lending_club_loan_two.csv`. Record the exact dataset
page URL with `--source-url`; the code does not guess the source or license.

### 3.2 Memory-efficient chunked processing

* The CSV header is read first (`nrows=0`); only a **whitelist of origination-time
  columns** is passed to `usecols` – the other ~120 columns of the real file are never loaded.
* The file is streamed with `pd.read_csv(..., chunksize=...)`. Each chunk is
  filtered to resolved loans, parsed, cleaned, feature-engineered and down-cast
  (`float32`, `int8`) *before* being appended – peak memory ≈ one raw chunk + the compact result.
* `--max-rows` allows quick development runs on a prefix of a huge file.
* The synthetic path writes to disk and re-reads in chunks, so the production code path is always exercised.

### 3.3 Target definition

Only **resolved** loans are used:

| `loan_status` | `default` |
|---|---|
| Fully Paid | 0 |
| Charged Off / Default | 1 |
| Current, Late, In Grace Period, … | *dropped (outcome not yet known)* |

### 3.4 Leakage control

**Core leakage columns (required by the project brief):**

| Column | Why it leaks |
|---|---|
| `total_pymnt` | Cumulative payments received – only observable after servicing |
| `recoveries` | Post-charge-off recovery; non-zero only if the loan already defaulted |
| `collection_recovery_fee` | Fee on recoveries – a direct consequence of default |
| `out_prncp` | Outstanding principal; encodes repayment progress (0 for finished loans) |
| `last_pymnt_d` | Date of last payment – reveals when payments stopped |
| `last_fico_range_high` | FICO from a post-origination credit pull – reflects post-loan distress |

The module also excludes related post-origination fields
(`total_pymnt_inv`, `total_rec_*`, `out_prncp_inv`, `last_pymnt_amnt`,
`last_fico_range_low`, `next_pymnt_d`, `last_credit_pull_d`, hardship_* and
settlement_* fields). Three layers of defence:

1. **Identify & log** – every leakage column present in the file header is logged
   (with reason) and written to `results/leakage_audit.txt`.
2. **Whitelist loading** – leakage columns are not in `usecols`, so they are never read.
3. **Defensive drop + assertion** – `drop_leakage_columns()` runs on every chunk and
   `assert_no_leakage()` is executed on the final dataset.

> `address`, `grade`, and `sub_grade` are never loaded or used as model features.
> `grade` / `sub_grade` are LendingClub's own
> risk output and are almost a deterministic function of `int_rate`.
> `addr_state` is **kept only as an audit attribute** for fairness analysis – it is **not** a model feature
> (geography is a well-known proxy for protected classes).

Smaller extracts may omit FICO, inquiries, delinquencies, or state. Missing fields are
kept missing, recorded in `data/processed/metadata.json`, excluded from user-entered
scoring controls, and explicitly marked unavailable in dashboard/fairness outputs.
No missing values are synthesized for these fields.

### 3.5 Temporal split (no time-travel leakage)

`temporal_train_test_split()` sorts by `issue_d` and splits at a **month-aligned
cutoff**: the oldest ~80 % of loans are the training set and the newest ~20 % the test set
(`--test-size`, or an explicit `--cutoff-date YYYY-MM-DD`). The function asserts
`max(train.issue_d) < min(test.issue_d)`. An optional `--embargo-months` removes
training loans issued right before the cutoff (useful when outcomes of recent
loans are only partially matured).

The same function is meant to be re-applied to the training set to carve out a
**time-ordered calibration slice** (fit on older loans, calibrate on newer ones).

### 3.6 Engineered features (origination-time only)

`term_months`, `fico_avg`, `emp_length_years`, `credit_history_years`
(`issue_d − earliest_cr_line`), `loan_to_income`, `payment_to_income`
(annual instalment ÷ income). Fixed domain-based clipping (e.g. DTI ∈ [0, 60]) is applied
here; **data-dependent steps (imputation, scaling, encoding) are deliberately left to
the scikit-learn Pipelines** so they are fitted on training data only.

### 3.7 Synthetic generator realism

* LendingClub column names and formats (`" 36 months"`, `"Dec-2015"`, `"10+ years"`, `loan_status` strings).
* Default probability is driven by FICO, DTI, income, loan-to-income, term, purpose,
  home ownership, credit history, revolving utilisation, inquiries, delinquencies and a
  mild vintage (macro) effect; interest rate / grade are derived from observed risk.
* Realistic missingness (`emp_length`, `revol_util`, `mort_acc`, `dti`) and censored
  recent vintages (`Current` / `Late` loans that must be filtered out).
* **Leakage columns are simulated with strong correlation to the outcome**, so keeping them would
  produce an unrealistically perfect model – a built-in demonstration of why they must go.
* Overall default rate ≈ 19 %.

> ⚠️ The synthetic data is for **pipeline demonstration only**. Metrics on it are
> illustrative and must not be interpreted as real credit performance.

---

## 4. CLI Reference – `src.data_prep`

```bash
python -m src.data_prep                                   # auto: real CSV if found, else synthetic
python -m src.data_prep --source synthetic --n-rows 50000 --seed 42
python -m src.data_prep --source synthetic --regenerate   # force re-generation
python -m src.data_prep --csv-path data/raw/accepted_2007_to_2018Q4.csv --chunksize 200000
python -m src.data_prep --csv-path data/raw/lending_club_loan_two.csv --source-url "<exact source page URL>"
python -m src.data_prep --csv-path <file> --max-rows 500000      # quick dev run
python -m src.data_prep --test-size 0.25
python -m src.data_prep --cutoff-date 2017-01-01 --embargo-months 3
```

**Outputs**

| File | Content |
|---|---|
| `data/raw/lendingclub_synthetic.csv` | Generated raw data (synthetic mode) |
| `data/processed/train.parquet`, `test.parquet` | Cleaned, leakage-free, time-ordered splits |
| `data/processed/metadata.json` | Feature lists, cutoff date, class balance, leakage columns dropped |
| `results/leakage_audit.txt` | Leakage columns found and why they were excluded |
| `results/vintage_summary.csv` | Loans & default rate per issue year |
| `results/eda_summary.csv`, `results/eda_overview.png` | Feature missingness/distributions and resolved-loan outcome/vintage overview |

**Programmatic API (used by later modules)**

```python
from src.data_prep import (
    load_or_prepare_data, temporal_train_test_split,
    MODEL_FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    TARGET, DATE_COL, AUDIT_COLUMNS,
    compute_installment, add_ratio_features,
)
train, test, meta = load_or_prepare_data()
```

---

## 5. Modeling & Calibration (`src/train_evaluate.py`)

* **Logistic Regression** (`class_weight="balanced"`) inside a `Pipeline`
  (median imputation + scaling for numerics, one-hot for categoricals).
* **LightGBM** inside a `Pipeline` (imputation + one-hot, native handling of non-linearity).
* **Calibration** of LightGBM with `CalibratedClassifierCV` (isotonic or sigmoid) on a
  time-ordered calibration slice using a frozen, pre-fitted pipeline.
* **Comparison table** (printed + `results/model_comparison.csv`) for
  Logistic Regression / Raw LightGBM / Calibrated LightGBM:
  ROC-AUC, PR-AUC, F1, Log-Loss, **Brier score**.
* **Plots:** `results/roc_pr_curves.png`, `results/calibration_curve.png`.
* **Artifacts:** `models/*.joblib`, `results/test_predictions.parquet` (consumed by the scoring/fairness step).

## 6. Risk Bands & Fairness (`src/scoring_fairness.py`)

| Band | Label | Calibrated PD |
|---|---|---|
| A | Very Low Risk | 0 – 5 % |
| B | Low Risk | 5 – 15 % |
| C | Medium Risk | 15 – 25 % |
| D | High Risk | 25 – 35 % |
| E | Very High Risk | > 35 % |

*Intermediate cut-offs for B/C/D are a default convention and are configurable.*

* Validation table per band: **count, mean predicted PD, actual observed default rate**
  → `results/score_bands_validation.csv`.
* Fairness / disparate-impact audit across `home_ownership` and `addr_state`:
  approval rate, False Positive Rate (good borrowers wrongly flagged), disparate-impact
  ratio (four-fifths rule) → `results/score_bands_fairness.png` (+ CSV).

## 7. Dashboard (`app/streamlit_app.py`)

Inputs: loan amount, term, interest rate, annual income, DTI, purpose, home ownership,
plus FICO and other credit details only when those fields exist in the training data.
Outputs: calibrated default probability, credit-risk band, top risk drivers,
model validation, EDA, and fairness audit. Unavailable source fields are identified
in the UI and are not represented as observed data. Local explanations use LightGBM's
feature contributions. Unspecified available features
are filled with training medians / modes; the instalment is computed from the amortisation formula.

---

## 8. Reproducibility

* Fixed random seeds (`--seed`, default 42) for data generation and (later) models.
* Pinned minimum versions in `requirements.txt`.
* Deterministic, time-ordered splits; all derived artifacts are written under `data/processed/`, `models/`, `results/`.

## 9. Scaling Beyond a Single Machine

The same logic ports directly to Spark / Dask: the per-chunk function
`_process_chunk()` is a pure transformation (a `mapInPandas` / `map_partitions` candidate), the temporal split is a
date filter, and LightGBM supports distributed training. For the full ~2.2 M-row LendingClub file, a laptop with 8–16 GB RAM is sufficient at the default chunk size.

## 10. Limitations & Responsible-Use Notes

* Only accepted (funded) loans are observed → **reject-inference / selection bias**.
* Synthetic metrics are illustrative; real-data performance will differ.
* Fairness metrics here are *audit diagnostics*, not legal compliance. Disparate impact on
  `home_ownership` / `addr_state` regions may reflect proxy effects; a production system
  requires legal review, protected-attribute analysis, and ongoing monitoring.
* Population drift between vintages (macro conditions) is only partly captured by a single temporal split.

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: src` | Run from project root with `python -m src.data_prep` |
| Date parsing yields many NaT | Month names are parsed with `%b-%Y`; use an English locale |
| Memory pressure on the full file | Lower `--chunksize` or use `--max-rows` |
| Want a new synthetic sample | `--source synthetic --regenerate --seed <n>` |
| Kaggle `.csv.gz` upload may be incomplete | Run `gzip -t data/raw/accepted_2007_to_2018Q4.csv.gz`; fix/re-download it if the check fails |
| Tests | Run `python -m unittest discover -s tests -v` |

### Single-command public-data run

From the repository root, after placing the complete CSV in `data/raw/`:

```bash
python -m src.pipeline \
  --csv-path data/raw/accepted_2007_to_2018Q4.csv.gz \
  --source-url "<exact Kaggle dataset page URL>"
```

The pipeline intentionally defaults to a real CSV. For a clearly labeled
synthetic-only demonstration, pass `--source synthetic`; those metrics do not
satisfy a requirement to evaluate on public data. Loan-level raw files are
ignored by Git and should not be committed.
