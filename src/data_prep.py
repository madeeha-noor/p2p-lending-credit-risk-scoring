"""
data_prep.py
============
Data acquisition, cleaning, leakage control and temporal splitting for the
"Peer-to-Peer Lending Default Risk & Credit Scoring Pipeline".

Responsibilities
----------------
1. Load the public LendingClub CSV with memory-efficient chunked processing
   (``pd.read_csv(..., chunksize=...)`` + column whitelist + dtype down-casting).
2. If no real CSV is available, generate a realistic 50,000-row synthetic dataset
   in the LendingClub schema (2012-2018) so the pipeline runs out-of-the-box.
3. Explicitly identify, log and drop post-origination leakage columns
   (``total_pymnt``, ``recoveries``, ``collection_recovery_fee``, ``out_prncp``,
   ``last_pymnt_d``, ``last_fico_range_high`` + related fields).
4. Produce a *temporal* train/test split on ``issue_d`` (no time-travel leakage).

Usage
-----
    python -m src.data_prep                       # auto (real CSV if found, else synthetic)
    python -m src.data_prep --source synthetic --n-rows 50000 --seed 42
    python -m src.data_prep --csv-path data/raw/accepted_2007_to_2018Q4.csv

Programmatic
------------
    from src.data_prep import load_or_prepare_data
    train, test, meta = load_or_prepare_data()
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

TRAIN_PATH = DATA_PROCESSED_DIR / "train.parquet"
TEST_PATH = DATA_PROCESSED_DIR / "test.parquet"
META_PATH = DATA_PROCESSED_DIR / "metadata.json"

SYNTHETIC_CSV_NAME = "lendingclub_synthetic.csv"
REAL_CSV_CANDIDATES = [
    "accepted_2007_to_2018Q4.csv",
    "accepted_2007_to_2018Q4.csv.gz",
    "lending_club_loan_two.csv",
    "lending_club.csv",
    "loan.csv",
    "lending_club_loans.csv",
]
GENERATOR_VERSION = "1.0"

logger = logging.getLogger("p2p.data_prep")

# --------------------------------------------------------------------------- #
# Schema definitions
# --------------------------------------------------------------------------- #
TARGET = "default"
DATE_COL = "issue_d"
AUDIT_COLUMNS = ["addr_state"]  # used ONLY for the fairness audit, never as a model feature

NUMERIC_FEATURES: List[str] = [
    "loan_amnt",
    "term_months",
    "int_rate",
    "installment",
    "annual_inc",
    "dti",
    "fico_avg",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "delinq_2yrs",
    "mort_acc",
    "pub_rec_bankruptcies",
    "emp_length_years",
    "credit_history_years",
    "loan_to_income",
    "payment_to_income",
]
CATEGORICAL_FEATURES: List[str] = ["purpose", "home_ownership", "verification_status"]
MODEL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
FINAL_COLUMNS: List[str] = [DATE_COL] + MODEL_FEATURES + AUDIT_COLUMNS + [TARGET]
FEATURE_SOURCE_COLUMNS: Dict[str, List[str]] = {
    "loan_amnt": ["loan_amnt"],
    "term_months": ["term"],
    "int_rate": ["int_rate"],
    "installment": ["loan_amnt", "int_rate", "term"],
    "annual_inc": ["annual_inc"],
    "dti": ["dti"],
    "fico_avg": ["fico_range_low", "fico_range_high"],
    "inq_last_6mths": ["inq_last_6mths"],
    "open_acc": ["open_acc"],
    "pub_rec": ["pub_rec"],
    "revol_bal": ["revol_bal"],
    "revol_util": ["revol_util"],
    "total_acc": ["total_acc"],
    "delinq_2yrs": ["delinq_2yrs"],
    "mort_acc": ["mort_acc"],
    "pub_rec_bankruptcies": ["pub_rec_bankruptcies"],
    "emp_length_years": ["emp_length"],
    "credit_history_years": ["issue_d", "earliest_cr_line"],
    "loan_to_income": ["loan_amnt", "annual_inc"],
    "payment_to_income": ["installment", "annual_inc"],
    "purpose": ["purpose"],
    "home_ownership": ["home_ownership"],
    "verification_status": ["verification_status"],
    "addr_state": ["addr_state"],
}

# Raw (LendingClub) columns that are origination-time and therefore safe to load.
RAW_WHITELIST: List[str] = [
    "id", "loan_amnt", "term", "int_rate", "installment", "emp_length", "home_ownership",
    "annual_inc", "verification_status", "issue_d", "loan_status", "purpose",
    "addr_state", "dti", "delinq_2yrs", "earliest_cr_line", "fico_range_low",
    "fico_range_high", "inq_last_6mths", "open_acc", "pub_rec", "revol_bal",
    "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies",
]
# Only these fields are necessary to define a resolved-loan target and time split.
# Other origination-time fields may be absent in smaller public extracts; they remain
# explicit NaN features and are reported as unavailable rather than fabricated.
ESSENTIAL_RAW_COLUMNS: List[str] = ["loan_amnt", "term", "int_rate", "issue_d", "loan_status"]
OPTIONAL_RAW_COLUMNS: List[str] = [
    col for col in RAW_WHITELIST if col not in ESSENTIAL_RAW_COLUMNS
]

STATUS_TO_TARGET: Dict[str, int] = {
    "Fully Paid": 0,
    "Does not meet the credit policy. Status:Fully Paid": 0,
    "Charged Off": 1,
    "Default": 1,
    "Does not meet the credit policy. Status:Charged Off": 1,
}

# --------------------------------------------------------------------------- #
# Leakage catalogue
# --------------------------------------------------------------------------- #
CORE_LEAKAGE_REASONS: Dict[str, str] = {
    "total_pymnt": "Cumulative payments received - only observable after the loan has been serviced.",
    "recoveries": "Post charge-off recovery amount; non-zero only if the loan already defaulted.",
    "collection_recovery_fee": "Fee charged on post-default recoveries - a direct consequence of default.",
    "out_prncp": "Outstanding principal; encodes repayment progress (0 for finished loans).",
    "last_pymnt_d": "Date of the last payment - reveals when payments stopped (loan lifetime).",
    "last_fico_range_high": "FICO from a post-origination credit pull - reflects post-loan distress.",
}
EXTENDED_LEAKAGE_REASONS: Dict[str, str] = {
    "total_pymnt_inv": "Payments received by investors - post-origination servicing data.",
    "total_rec_prncp": "Principal received to date - post-origination servicing data.",
    "total_rec_int": "Interest received to date - post-origination servicing data.",
    "total_rec_late_fee": "Late fees received - only exist after missed payments.",
    "out_prncp_inv": "Outstanding principal (investor portion) - encodes repayment progress.",
    "last_pymnt_amnt": "Amount of last payment - post-origination servicing data.",
    "last_fico_range_low": "FICO (low) from a post-origination credit pull.",
    "next_pymnt_d": "Next scheduled payment date - exists only for live loans.",
    "last_credit_pull_d": "Date of the most recent credit pull - post-origination.",
    "debt_settlement_flag": "Debt-settlement indicator - only set after distress.",
    "settlement_status": "Settlement outcome - post-default information.",
    "settlement_date": "Settlement date - post-default information.",
    "settlement_amount": "Settlement amount - post-default information.",
    "settlement_percentage": "Settlement percentage - post-default information.",
    "settlement_term": "Settlement term - post-default information.",
    "hardship_flag": "Hardship plan indicator - post-origination.",
    "hardship_status": "Hardship plan status - post-origination.",
    "hardship_type": "Hardship plan type - post-origination.",
    "hardship_reason": "Hardship reason - post-origination.",
    "hardship_start_date": "Hardship start date - post-origination.",
    "hardship_end_date": "Hardship end date - post-origination.",
}
ALL_LEAKAGE_REASONS: Dict[str, str] = {**CORE_LEAKAGE_REASONS, **EXTENDED_LEAKAGE_REASONS}
CORE_LEAKAGE_COLUMNS: List[str] = list(CORE_LEAKAGE_REASONS)


# --------------------------------------------------------------------------- #
# Logging helper
# --------------------------------------------------------------------------- #
def setup_logging(level: int = logging.INFO) -> None:
    """Configure console logging (idempotent)."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
            stream=sys.stdout,
        )
    else:
        root.setLevel(level)


# --------------------------------------------------------------------------- #
# Leakage handling
# --------------------------------------------------------------------------- #
def identify_leakage_columns(columns: Iterable[str]) -> List[str]:
    """Return the subset of ``columns`` that are known post-origination leakage fields."""
    return [c for c in columns if c in ALL_LEAKAGE_REASONS]


def drop_leakage_columns(df: pd.DataFrame, log: bool = True) -> pd.DataFrame:
    """Drop every known leakage column present in ``df`` (and log what was removed)."""
    present = identify_leakage_columns(df.columns)
    if present and log:
        logger.warning("Dropping %d leakage column(s): %s", len(present), present)
    return df.drop(columns=present) if present else df


def assert_no_leakage(df: pd.DataFrame) -> None:
    """Raise if any leakage column survived into the modelling dataset."""
    leaked = identify_leakage_columns(df.columns)
    if leaked:
        raise AssertionError(f"Leakage columns still present in dataset: {leaked}")


def log_and_save_leakage_audit(found: List[str], source: str, n_header_cols: int,
                               n_loaded_cols: int) -> Path:
    """Log leakage columns found in the raw file and write ``results/leakage_audit.txt``."""
    core_found = [c for c in found if c in CORE_LEAKAGE_REASONS]
    ext_found = [c for c in found if c not in CORE_LEAKAGE_REASONS]
    core_missing = [c for c in CORE_LEAKAGE_COLUMNS if c not in found]

    logger.warning("LEAKAGE AUDIT | %d post-origination column(s) identified in '%s'", len(found), source)
    for c in core_found:
        logger.warning("  [CORE]     %-24s -> DROPPED | %s", c, CORE_LEAKAGE_REASONS[c])
    for c in ext_found:
        logger.warning("  [EXTENDED] %-24s -> DROPPED | %s", c, EXTENDED_LEAKAGE_REASONS[c])
    if core_missing:
        logger.info("  Core leakage columns not present in this file: %s", core_missing)

    lines = [
        "LEAKAGE AUDIT - post-origination columns excluded from the modelling dataset",
        f"Generated : {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"Source    : {source}",
        f"Header columns: {n_header_cols} | Loaded origination-time columns: {n_loaded_cols}",
        "",
        "Handling: leakage columns are excluded at read time (not in the usecols whitelist),",
        "defensively dropped per chunk, and the final dataset is asserted leakage-free.",
        "",
        "CORE leakage columns (required):",
    ]
    for c in CORE_LEAKAGE_COLUMNS:
        status = "FOUND & DROPPED" if c in found else "not present in file"
        lines.append(f"  - {c:<26} [{status}] {CORE_LEAKAGE_REASONS[c]}")
    lines.append("")
    lines.append("EXTENDED leakage columns found & dropped:")
    if ext_found:
        lines += [f"  - {c:<26} {EXTENDED_LEAKAGE_REASONS[c]}" for c in ext_found]
    else:
        lines.append("  (none)")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "leakage_audit.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Leakage audit written to %s", path)
    return path


# --------------------------------------------------------------------------- #
# Small parsing / feature utilities (shared with the Streamlit app)
# --------------------------------------------------------------------------- #
def compute_installment(loan_amnt, int_rate, term_months) -> np.ndarray:
    """Standard amortisation formula. ``int_rate`` is in percent (e.g. 13.5)."""
    p = np.asarray(loan_amnt, dtype="float64")
    r = np.asarray(int_rate, dtype="float64") / 1200.0
    n = np.asarray(term_months, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        pay = np.where(r > 0, p * r / (1.0 - (1.0 + r) ** (-n)), p / n)
    return pay


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add affordability ratios (needs loan_amnt, installment, annual_inc). Returns ``df``."""
    inc = df["annual_inc"].astype("float64")
    inc = inc.where(inc > 0)
    df["loan_to_income"] = (df["loan_amnt"].astype("float64") / inc).clip(0, 5)
    df["payment_to_income"] = (df["installment"].astype("float64") * 12.0 / inc).clip(0, 5)
    return df


def _to_numeric(s: pd.Series) -> pd.Series:
    """Robust numeric conversion; handles strings such as '13.56%'."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("float64")
    cleaned = s.astype(str).str.replace("%", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def _parse_term(s: pd.Series) -> pd.Series:
    """' 36 months' -> 36.0"""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("float64")
    return pd.to_numeric(s.astype(str).str.extract(r"(\d+)")[0], errors="coerce")


def _parse_emp_length(s: pd.Series) -> pd.Series:
    """'10+ years' -> 10, '< 1 year' -> 0, 'n/a'/NaN -> NaN."""
    s = s.astype("object")
    num = pd.to_numeric(s.astype(str).str.extract(r"(\d+)")[0], errors="coerce").astype("float64")
    lt_one = s.astype(str).str.strip().str.startswith("<")
    return num.where(~lt_one, 0.0)


# --------------------------------------------------------------------------- #
# Chunk processing (pure transformation: raw LendingClub chunk -> clean features)
# --------------------------------------------------------------------------- #
def _process_chunk(chunk: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Label, parse, clean and feature-engineer a raw chunk. Returns None if nothing survives."""
    chunk = drop_leakage_columns(chunk, log=False)  # defensive; whitelist already excludes them
    available_columns = set(chunk.columns)

    for col in OPTIONAL_RAW_COLUMNS:
        if col not in chunk.columns:
            chunk[col] = np.nan

    # --- Target: keep only resolved loans --------------------------------- #
    status = chunk["loan_status"].astype(str).str.strip()
    target = status.map(STATUS_TO_TARGET)
    keep = target.notna()
    if not keep.any():
        return None
    chunk = chunk.loc[keep].copy()
    target = target.loc[keep].astype("int8")

    # --- Dates ------------------------------------------------------------ #
    issue = pd.to_datetime(chunk["issue_d"], format="%b-%Y", errors="coerce")
    earliest = pd.to_datetime(chunk["earliest_cr_line"], format="%b-%Y", errors="coerce")

    # --- Numerics --------------------------------------------------------- #
    loan_amnt = _to_numeric(chunk["loan_amnt"])
    term_months = _parse_term(chunk["term"])
    int_rate = _to_numeric(chunk["int_rate"])
    installment = _to_numeric(chunk["installment"])
    installment = installment.fillna(
        pd.Series(compute_installment(loan_amnt, int_rate, term_months), index=chunk.index)
    )
    annual_inc = _to_numeric(chunk["annual_inc"])
    annual_inc = annual_inc.where(annual_inc > 0).clip(upper=1_000_000)  # fixed domain cap
    fico_low = _to_numeric(chunk["fico_range_low"])
    fico_high = _to_numeric(chunk["fico_range_high"]).fillna(fico_low)

    out = pd.DataFrame(
        {
            DATE_COL: issue,
            "loan_amnt": loan_amnt,
            "term_months": term_months,
            "int_rate": int_rate,
            "installment": installment,
            "annual_inc": annual_inc,
            "dti": _to_numeric(chunk["dti"]).clip(0, 60),          # raw data contains -1 and 999
            "fico_avg": (fico_low + fico_high) / 2.0,
            "inq_last_6mths": _to_numeric(chunk["inq_last_6mths"]),
            "open_acc": _to_numeric(chunk["open_acc"]),
            "pub_rec": _to_numeric(chunk["pub_rec"]),
            "revol_bal": _to_numeric(chunk["revol_bal"]),
            "revol_util": _to_numeric(chunk["revol_util"]).clip(0, 150),
            "total_acc": _to_numeric(chunk["total_acc"]),
            "delinq_2yrs": _to_numeric(chunk["delinq_2yrs"]),
            "mort_acc": _to_numeric(chunk["mort_acc"]),
            "pub_rec_bankruptcies": _to_numeric(chunk["pub_rec_bankruptcies"]),
            "emp_length_years": _parse_emp_length(chunk["emp_length"]),
            "credit_history_years": ((issue - earliest).dt.days / 365.25).clip(lower=0),
        },
        index=chunk.index,
    )
    out = add_ratio_features(out)

    # --- Categoricals ------------------------------------------------------ #
    for column in ("purpose", "home_ownership", "verification_status"):
        values = chunk[column].astype("string").str.strip()
        values = values.mask(values.str.lower().isin(["", "nan", "none", "<na>"]))
        if column == "purpose":
            values = values.str.lower()
        elif column == "home_ownership":
            values = values.str.upper().replace({"NONE": "OTHER", "ANY": "OTHER"})
        out[column] = values
    if "addr_state" in available_columns:
        state = chunk["addr_state"].astype("string").str.strip().str.upper()
        out["addr_state"] = state.mask(state.isin(["", "NAN", "NONE", "<NA>"]), "UNK")
    else:
        out["addr_state"] = "Unavailable"
    out[TARGET] = target
    loan_id = chunk["id"].astype("string").fillna("").str.strip()
    out["loan_id"] = loan_id

    # --- Essential-field validity ----------------------------------------- #
    out = out.dropna(subset=[DATE_COL, "loan_amnt", "int_rate", "term_months"])

    # --- Memory: down-cast numerics --------------------------------------- #
    for col in NUMERIC_FEATURES:
        out[col] = out[col].astype("float32")
    return out[FINAL_COLUMNS + ["loan_id"]]


# --------------------------------------------------------------------------- #
# Chunked CSV loader
# --------------------------------------------------------------------------- #
def load_lendingclub_chunked(
    csv_path: Path,
    chunksize: int = 200_000,
    max_rows: Optional[int] = None,
) -> Tuple[pd.DataFrame, dict]:
    """
    Stream a LendingClub CSV in chunks and return the cleaned, leakage-free dataset.

    Only whitelisted origination-time columns are loaded (``usecols``); leakage columns
    present in the header are identified, logged and excluded. Each chunk is processed
    and down-cast before being appended, keeping peak memory low.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    leakage_found = identify_leakage_columns(header)

    usecols = [c for c in RAW_WHITELIST if c in header]
    missing_essential = [c for c in ESSENTIAL_RAW_COLUMNS if c not in usecols]
    if missing_essential:
        raise ValueError(
            f"CSV is missing essential LendingClub columns: {missing_essential}. "
            "Is this the right file?"
        )
    missing_optional = [c for c in OPTIONAL_RAW_COLUMNS if c not in usecols]
    if missing_optional:
        logger.info("Optional columns absent (filled with NaN): %s", missing_optional)

    log_and_save_leakage_audit(leakage_found, csv_path.name, len(header), len(usecols))
    logger.info(
        "Chunked load of %s | header cols=%d | loading %d whitelisted | chunksize=%s | max_rows=%s",
        csv_path.name, len(header), len(usecols), f"{chunksize:,}",
        f"{max_rows:,}" if max_rows else "all",
    )

    frames: List[pd.DataFrame] = []
    rows_read = rows_labeled = 0
    n_chunks = 0
    with pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize, low_memory=False) as reader:
        for chunk in reader:
            if max_rows is not None:
                remaining = max_rows - rows_read
                if remaining <= 0:
                    break
                chunk = chunk.iloc[:remaining]
            rows_read += len(chunk)
            n_chunks += 1
            processed = _process_chunk(chunk)
            if processed is not None and len(processed):
                rows_labeled += len(processed)
                frames.append(processed)
            logger.info("  chunk %3d | rows read=%s | rows kept so far=%s",
                        n_chunks, f"{rows_read:,}", f"{rows_labeled:,}")

    if not frames:
        raise ValueError("No resolved loans (Fully Paid / Charged Off / Default) found in the CSV.")

    df = pd.concat(frames, ignore_index=True)
    before_dedup = len(df)
    known_ids = df["loan_id"].ne("")
    df = pd.concat(
        [
            df.loc[~known_ids],
            df.loc[known_ids].drop_duplicates(subset=["loan_id"], keep="first"),
        ],
        ignore_index=True,
    )
    duplicate_ids_removed = before_dedup - len(df)
    df = df.drop(columns=["loan_id"])
    df = df.sort_values(DATE_COL, kind="stable").reset_index(drop=True)
    assert_no_leakage(df)

    stats = {
        "csv_file": csv_path.name,
        "n_chunks": n_chunks,
        "rows_read": int(rows_read),
        "rows_resolved_kept": int(len(df)),
        "rows_discarded_unresolved_or_invalid": int(rows_read - rows_labeled),
        "rows_after_deduplication": int(len(df)),
        "duplicate_ids_removed": int(duplicate_ids_removed),
        "header_columns": len(header),
        "loaded_columns": len(usecols),
        "available_raw_columns": usecols,
        "unavailable_raw_columns": [c for c in RAW_WHITELIST if c not in usecols],
        "leakage_columns_dropped": leakage_found,
    }
    logger.info(
        "Load complete | read=%s rows | kept=%s resolved loans | discarded=%s (Current/Late/invalid) | "
        "memory=%.1f MB",
        f"{rows_read:,}", f"{len(df):,}", f"{rows_read - rows_labeled:,}",
        df.memory_usage(deep=True).sum() / 1e6,
    )
    return df, stats


# --------------------------------------------------------------------------- #
# Synthetic LendingClub-schema generator
# --------------------------------------------------------------------------- #
_MONTH_NAMES = np.array(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                         "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])

_PURPOSES: Dict[str, Tuple[float, float]] = {  # purpose: (share, log-odds effect)
    "debt_consolidation": (0.570, 0.00),
    "credit_card": (0.210, -0.12),
    "home_improvement": (0.060, -0.08),
    "other": (0.060, 0.12),
    "major_purchase": (0.020, -0.02),
    "small_business": (0.015, 0.45),
    "car": (0.015, -0.15),
    "medical": (0.010, 0.18),
    "moving": (0.008, 0.15),
    "vacation": (0.007, 0.10),
    "house": (0.006, 0.10),
    "renewable_energy": (0.001, 0.10),
}
_STATES = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH "
           "NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC").split()
_TOP_STATE_SHARE = {
    "CA": 0.140, "NY": 0.090, "TX": 0.080, "FL": 0.070, "IL": 0.040, "NJ": 0.040, "PA": 0.035,
    "OH": 0.030, "GA": 0.030, "VA": 0.030, "NC": 0.030, "MI": 0.025, "MD": 0.030, "MA": 0.025,
    "AZ": 0.025, "WA": 0.025, "CO": 0.022, "MN": 0.015, "CT": 0.015, "NV": 0.017,
}
_HOME_EFFECT = {"RENT": 0.12, "MORTGAGE": -0.10, "OWN": 0.0, "OTHER": 0.10}
_VERIFY_EFFECT = {"Verified": 0.10, "Source Verified": 0.05, "Not Verified": 0.0}
_YEAR_EFFECT = {2012: -0.10, 2013: -0.05, 2014: 0.00, 2015: 0.08, 2016: 0.12, 2017: 0.15, 2018: 0.10}
_SNAPSHOT_IDX = 2019 * 12  # data "as of" Jan-2019 (month index = year*12 + month-1)


def _month_index_to_str(idx: np.ndarray) -> np.ndarray:
    """Locale-independent 'Mon-YYYY' strings from integer month indices."""
    idx = np.asarray(idx, dtype=int)
    return np.char.add(np.char.add(_MONTH_NAMES[idx % 12], "-"), (idx // 12).astype(str))


def _solve_intercept(base_logit: np.ndarray, target_rate: float) -> float:
    """Bisection for the intercept that yields the desired mean default probability."""
    lo, hi = -15.0, 15.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if (1.0 / (1.0 + np.exp(-(mid + base_logit)))).mean() > target_rate:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def generate_synthetic_lendingclub(
    n_rows: int = 50_000,
    seed: int = 42,
    start: str = "2012-01",
    end: str = "2018-12",
    target_default_rate: float = 0.19,
) -> pd.DataFrame:
    """
    Generate a realistic synthetic dataset in the LendingClub accepted-loans schema.

    Includes origination-time fields AND simulated post-origination leakage fields
    (strongly outcome-correlated) so that the leakage-removal step is meaningful.
    Loan statuses include Fully Paid / Charged Off / Default plus unresolved
    Current / Late loans (concentrated in recent vintages) that must be filtered out.
    """
    rng = np.random.default_rng(seed)
    n = int(n_rows)

    # ---- Issue dates: volume grows over time (as on the real platform) --- #
    months = pd.period_range(start=start, end=end, freq="M").to_timestamp()
    w = np.linspace(0.6, 1.6, len(months))
    w = w / w.sum()
    month_pick = rng.choice(len(months), size=n, p=w)
    issue_year = months.year.to_numpy()[month_pick]
    issue_month = months.month.to_numpy()[month_pick]
    issue_idx = issue_year * 12 + issue_month - 1

    # ---- Borrower attributes ---------------------------------------------- #
    fico_low = np.clip(rng.normal(697, 32, n), 660, 845)
    fico_low = (np.round(fico_low / 5) * 5).astype(int)
    fico_high = fico_low + 4

    annual_inc = np.round(np.clip(rng.lognormal(11.05, 0.55, n), 12_000, 1_500_000))
    dti = np.round(np.clip(rng.gamma(4.5, 4.2, n), 0, 45), 2)

    loan_amnt = rng.lognormal(9.5, 0.6, n) * (annual_inc / 70_000) ** 0.3
    loan_amnt = np.round(np.clip(loan_amnt, 1_000, 40_000) / 25) * 25

    p60 = np.clip(0.12 + loan_amnt / 40_000 * 0.45, 0.10, 0.60)
    is60 = rng.random(n) < p60
    term_m = np.where(is60, 60, 36)

    emp_years = rng.choice(np.arange(11), size=n,
                           p=[0.08, 0.07, 0.09, 0.08, 0.06, 0.06, 0.04, 0.04, 0.04, 0.03, 0.41])
    emp_map = {0: "< 1 year", 1: "1 year", **{k: f"{k} years" for k in range(2, 10)}, 10: "10+ years"}
    emp_length = np.array([emp_map[k] for k in emp_years], dtype=object)
    emp_length[rng.random(n) < 0.06] = np.nan

    home = rng.choice(["RENT", "MORTGAGE", "OWN", "OTHER"], size=n, p=[0.40, 0.48, 0.11, 0.01])
    verification = rng.choice(["Verified", "Source Verified", "Not Verified"], size=n,
                              p=[0.32, 0.38, 0.30])

    purpose_names = list(_PURPOSES)
    p_purpose = np.array([_PURPOSES[k][0] for k in purpose_names])
    purpose = rng.choice(purpose_names, size=n, p=p_purpose / p_purpose.sum())

    rest_share = (1.0 - sum(_TOP_STATE_SHARE.values())) / (len(_STATES) - len(_TOP_STATE_SHARE))
    p_state = np.array([_TOP_STATE_SHARE.get(s, rest_share) for s in _STATES])
    addr_state = rng.choice(_STATES, size=n, p=p_state / p_state.sum())
    state_effect_map = dict(zip(_STATES, rng.normal(0.0, 0.10, len(_STATES))))

    inq = np.clip(rng.poisson(0.7, n), 0, 8)
    delinq = np.clip(rng.poisson(0.25, n), 0, 10)
    pub_rec = np.clip(rng.poisson(0.15, n), 0, 5)
    pub_rec_bk = np.minimum(pub_rec, rng.binomial(1, 0.6, n))
    open_acc = np.clip(rng.poisson(11, n), 2, 40)
    total_acc = open_acc + rng.poisson(14, n)
    revol_util = np.round(np.clip(rng.normal(52, 24, n), 0, 130), 1)
    revol_bal = np.round(revol_util / 100.0 * rng.lognormal(9.9, 0.7, n))
    mort_acc = np.clip(rng.poisson(np.where(home == "MORTGAGE", 1.9, 0.45)), 0, 10).astype(float)
    hist_years = np.clip(rng.gamma(6.0, 2.6, n) + 3.0, 3.0, 55.0)
    earliest_idx = issue_idx - np.round(hist_years * 12).astype(int)

    # ---- Latent credit risk ------------------------------------------------ #
    purpose_eff = pd.Series(purpose).map({k: v[1] for k, v in _PURPOSES.items()}).to_numpy()
    home_eff = pd.Series(home).map(_HOME_EFFECT).to_numpy()
    verify_eff = pd.Series(verification).map(_VERIFY_EFFECT).to_numpy()
    state_eff = pd.Series(addr_state).map(state_effect_map).to_numpy()
    year_eff = pd.Series(issue_year).map(_YEAR_EFFECT).fillna(0.0).to_numpy()

    risk = (
        -0.024 * (fico_low - 697)
        + 0.022 * (dti - 19)
        + 0.30 * is60
        - 0.30 * np.log(annual_inc / 65_000)
        + 0.90 * np.clip(loan_amnt / annual_inc, 0, 1.0)
        + 0.07 * inq
        + 0.12 * delinq
        + 0.15 * pub_rec
        + 0.007 * (revol_util - 52)
        - 0.010 * (hist_years - 18)
        + purpose_eff + home_eff + verify_eff + state_eff
    )

    # Lender-observed risk -> interest rate -> grade
    risk_obs = risk + rng.normal(0, 0.30, n)
    z = (risk_obs - risk_obs.mean()) / risk_obs.std()
    int_rate = np.round(
        np.clip(13.0 + 4.2 * z + 1.3 * is60 + rng.normal(0, 0.6, n), 5.32, 30.99), 2
    )
    edges = np.array([8.0, 11.0, 14.5, 18.0, 22.0, 26.0])
    g_idx = np.digitize(int_rate, edges)
    lows = np.concatenate([[5.0], edges])
    highs = np.concatenate([edges, [31.0]])
    frac = (int_rate - lows[g_idx]) / (highs[g_idx] - lows[g_idx])
    sub_num = np.minimum((frac * 5).astype(int), 4) + 1
    grade = np.array(list("ABCDEFG"))[g_idx]
    sub_grade = np.char.add(grade.astype(str), sub_num.astype(str))

    installment = np.round(compute_installment(loan_amnt, int_rate, term_m), 2)

    # ---- Default outcome (calibrated to the target base rate) ------------- #
    base_logit = risk + year_eff + rng.normal(0, 0.45, n)  # noise = unobserved factors
    intercept = _solve_intercept(base_logit, target_default_rate)
    p_default = 1.0 / (1.0 + np.exp(-(intercept + base_logit)))
    defaulted = rng.random(n) < p_default

    # ---- Loan status incl. censored (unresolved) recent loans ------------- #
    months_elapsed = (_SNAPSHOT_IDX - issue_idx).astype(float)
    frac_remaining = np.clip(1.0 - months_elapsed / term_m, 0.0, 1.0)
    is_current = rng.random(n) < 0.5 * frac_remaining
    is_late = (~is_current) & (rng.random(n) < 0.012)
    status = np.where(
        is_current, "Current",
        np.where(is_late, "Late (31-120 days)",
                 np.where(defaulted,
                          np.where(rng.random(n) < 0.03, "Default", "Charged Off"),
                          "Fully Paid")),
    )
    is_paid = status == "Fully Paid"
    is_co = (status == "Charged Off") | (status == "Default")
    is_finished = is_paid | is_co

    # ---- Simulated post-origination (LEAKAGE) columns --------------------- #
    scheduled_total = installment * term_m
    interest_total = scheduled_total - loan_amnt
    paid_total = loan_amnt + interest_total * rng.uniform(0.35, 1.0, n)  # prepayment saves interest
    co_total = scheduled_total * rng.beta(2, 3, n) * 0.85
    partial_total = scheduled_total * (1.0 - frac_remaining)
    total_pymnt = np.round(np.where(is_paid, paid_total, np.where(is_co, co_total, partial_total)), 2)
    total_pymnt_inv = np.round(total_pymnt * rng.uniform(0.97, 1.0, n), 2)
    recoveries = np.round(
        np.where(is_co & (rng.random(n) < 0.55), loan_amnt * rng.beta(1.5, 8.0, n), 0.0), 2)
    collection_recovery_fee = np.round(recoveries * 0.18, 2)
    out_prncp = np.round(np.where(is_finished, 0.0, loan_amnt * frac_remaining), 2)
    total_rec_prncp = np.round(np.where(is_paid, loan_amnt, np.minimum(loan_amnt, total_pymnt * 0.8)), 2)
    total_rec_int = np.round(np.clip(total_pymnt - total_rec_prncp, 0, None), 2)
    total_rec_late_fee = np.where(is_co, rng.choice([0.0, 0.0, 15.0, 30.0, 45.0], n), 0.0)
    last_pymnt_amnt = np.round(np.where(is_co, installment * rng.uniform(0, 1, n), installment), 2)

    off_paid = np.floor(term_m * rng.uniform(0.5, 1.0, n))
    off_co = np.floor(term_m * rng.uniform(0.05, 0.55, n))
    off_cur = np.maximum(months_elapsed - 1, 0)
    offset = np.where(is_paid, off_paid, np.where(is_co, off_co, off_cur))
    last_idx = np.minimum(issue_idx + offset.astype(int), _SNAPSHOT_IDX)
    last_pymnt_d = _month_index_to_str(last_idx).astype(object)

    last_high = np.where(
        is_paid, fico_high + rng.normal(8, 30, n),
        np.where(is_co, fico_high - rng.normal(95, 55, n), fico_high + rng.normal(0, 25, n)))
    last_high = (np.round(np.clip(last_high, 499, 850) / 5) * 5).astype(int)
    last_low = last_high - 4

    live = ~is_finished
    next_pymnt_d = np.where(live, "Feb-2019", None).astype(object)
    last_credit_pull_d = np.where(live, "Jan-2019", last_pymnt_d).astype(object)

    # ---- Realistic missingness -------------------------------------------- #
    revol_util_out = revol_util.astype(float)
    revol_util_out[rng.random(n) < 0.003] = np.nan
    dti_out = dti.astype(float)
    dti_out[rng.random(n) < 0.001] = np.nan
    mort_acc[rng.random(n) < 0.04] = np.nan

    df = pd.DataFrame(
        {
            "id": 10_000_000 + np.arange(n),
            "loan_amnt": loan_amnt,
            "funded_amnt": loan_amnt,
            "term": np.where(is60, " 60 months", " 36 months"),
            "int_rate": int_rate,
            "installment": installment,
            "grade": grade,
            "sub_grade": sub_grade,
            "emp_length": emp_length,
            "home_ownership": home,
            "annual_inc": annual_inc,
            "verification_status": verification,
            "issue_d": _month_index_to_str(issue_idx),
            "loan_status": status,
            "purpose": purpose,
            "addr_state": addr_state,
            "dti": dti_out,
            "delinq_2yrs": delinq,
            "earliest_cr_line": _month_index_to_str(earliest_idx),
            "fico_range_low": fico_low,
            "fico_range_high": fico_high,
            "inq_last_6mths": inq,
            "open_acc": open_acc,
            "pub_rec": pub_rec,
            "revol_bal": revol_bal,
            "revol_util": revol_util_out,
            "total_acc": total_acc,
            "mort_acc": mort_acc,
            "pub_rec_bankruptcies": pub_rec_bk,
            # ---- post-origination leakage columns (to be dropped downstream) ----
            "total_pymnt": total_pymnt,
            "total_pymnt_inv": total_pymnt_inv,
            "total_rec_prncp": total_rec_prncp,
            "total_rec_int": total_rec_int,
            "total_rec_late_fee": total_rec_late_fee,
            "recoveries": recoveries,
            "collection_recovery_fee": collection_recovery_fee,
            "out_prncp": out_prncp,
            "out_prncp_inv": out_prncp,
            "last_pymnt_d": last_pymnt_d,
            "last_pymnt_amnt": last_pymnt_amnt,
            "next_pymnt_d": next_pymnt_d,
            "last_credit_pull_d": last_credit_pull_d,
            "last_fico_range_high": last_high,
            "last_fico_range_low": last_low,
        }
    )
    logger.info(
        "Synthetic data generated | rows=%s | issue years %d-%d | true default prob mean=%.3f | "
        "status mix: %s",
        f"{n:,}", int(issue_year.min()), int(issue_year.max()), float(p_default.mean()),
        df["loan_status"].value_counts(normalize=True).round(3).to_dict(),
    )
    return df


def ensure_synthetic_csv(n_rows: int = 50_000, seed: int = 42, regenerate: bool = False) -> Path:
    """Create (or reuse) ``data/raw/lendingclub_synthetic.csv`` for the given settings."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_RAW_DIR / SYNTHETIC_CSV_NAME
    meta_path = csv_path.with_suffix(".meta.json")
    wanted = {"n_rows": int(n_rows), "seed": int(seed), "generator_version": GENERATOR_VERSION}

    if csv_path.exists() and meta_path.exists() and not regenerate:
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            existing = {}
        if existing == wanted:
            logger.info("Reusing existing synthetic dataset: %s", csv_path)
            return csv_path

    logger.info("Generating synthetic LendingClub-schema dataset (%s rows, seed=%d)...",
                f"{n_rows:,}", seed)
    df = generate_synthetic_lendingclub(n_rows=n_rows, seed=seed)
    df.to_csv(csv_path, index=False)
    meta_path.write_text(json.dumps(wanted), encoding="utf-8")
    logger.info("Synthetic raw data saved to %s (%.1f MB)", csv_path, csv_path.stat().st_size / 1e6)
    return csv_path


# --------------------------------------------------------------------------- #
# Source resolution
# --------------------------------------------------------------------------- #
def find_real_csv(explicit: Optional[str] = None) -> Optional[Path]:
    """Locate a real LendingClub CSV: explicit path > env var > known names in data/raw/."""
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"--csv-path does not exist: {p}")
        return p
    env = os.environ.get("LENDINGCLUB_CSV")
    if env and Path(env).exists():
        return Path(env)
    for name in REAL_CSV_CANDIDATES:
        p = DATA_RAW_DIR / name
        if p.exists():
            return p
    return None


# --------------------------------------------------------------------------- #
# Temporal split
# --------------------------------------------------------------------------- #
def temporal_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    cutoff_date: Optional[str] = None,
    embargo_months: int = 0,
    date_col: str = DATE_COL,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """
    Time-ordered split: train = loans issued strictly BEFORE the cutoff, test = on/after it.

    * cutoff_date=None -> month-aligned (1 - test_size) quantile of ``issue_d``.
    * embargo_months>0 -> additionally removes train loans issued within that many months
      before the cutoff (guards against partially matured outcomes bleeding across the split).

    The function can be re-applied to the training set to obtain a time-ordered
    calibration slice (older = fit, newer = calibrate).
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be in (0, 1)")
    df = df.sort_values(date_col, kind="stable").reset_index(drop=True)

    if cutoff_date is None:
        cutoff = pd.Timestamp(df[date_col].quantile(1.0 - test_size)).to_period("M").to_timestamp()
    else:
        cutoff = pd.Timestamp(cutoff_date)

    train_end = cutoff - pd.DateOffset(months=int(embargo_months)) if embargo_months else cutoff
    train = df[df[date_col] < train_end]
    test = df[df[date_col] >= cutoff]
    if train.empty or test.empty:
        raise ValueError(f"Temporal split at {cutoff.date()} produced an empty train or test set.")
    assert train[date_col].max() < test[date_col].min(), "Temporal leakage: train/test dates overlap"
    return train.reset_index(drop=True), test.reset_index(drop=True), cutoff


def vintage_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Loans and default rate by issue year (a quick population-drift diagnostic)."""
    g = df.groupby(df[DATE_COL].dt.year)[TARGET]
    out = g.agg(n_loans="size", n_defaults="sum", default_rate="mean")
    out.index.name = "issue_year"
    return out.round({"default_rate": 4})


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def prepare_data(
    source: str = "auto",
    csv_path: Optional[str] = None,
    source_url: Optional[str] = None,
    n_rows: int = 50_000,
    seed: int = 42,
    chunksize: int = 200_000,
    test_size: float = 0.2,
    cutoff_date: Optional[str] = None,
    embargo_months: int = 0,
    max_rows: Optional[int] = None,
    regenerate: bool = False,
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Full data-prep pipeline. Returns ``(train_df, test_df, metadata)``."""
    if source not in {"auto", "csv", "synthetic"}:
        raise ValueError("source must be one of: auto, csv, synthetic")

    if source == "synthetic":
        path, mode = ensure_synthetic_csv(n_rows, seed, regenerate), "synthetic"
    elif source == "csv" or csv_path:
        path = find_real_csv(csv_path)
        if path is None:
            raise FileNotFoundError(
                "No LendingClub CSV found. Place it in data/raw/, pass --csv-path, "
                "or set LENDINGCLUB_CSV."
            )
        mode = "real"
    else:  # auto
        path = find_real_csv(None)
        if path is not None:
            mode = "real"
            logger.info("Real LendingClub CSV detected: %s", path)
        else:
            logger.warning("No real LendingClub CSV found in %s -> using synthetic fallback.", DATA_RAW_DIR)
            path, mode = ensure_synthetic_csv(n_rows, seed, regenerate), "synthetic"

    df, load_stats = load_lendingclub_chunked(path, chunksize=chunksize, max_rows=max_rows)
    train, test, cutoff = temporal_train_test_split(
        df, test_size=test_size, cutoff_date=cutoff_date, embargo_months=embargo_months
    )

    logger.info("TEMPORAL SPLIT on '%s' | cutoff = %s (train < cutoff <= test)", DATE_COL, cutoff.date())
    logger.info("  TRAIN: %s loans | %s -> %s | default rate %.2f%%",
                f"{len(train):,}", train[DATE_COL].min().date(), train[DATE_COL].max().date(),
                100 * train[TARGET].mean())
    logger.info("  TEST : %s loans | %s -> %s | default rate %.2f%%",
                f"{len(test):,}", test[DATE_COL].min().date(), test[DATE_COL].max().date(),
                100 * test[TARGET].mean())

    vint = vintage_summary(df)
    logger.info("Vintage summary:\n%s", vint.to_string())

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_mode": mode,
        "source_file": str(path.name),
        "source_url": source_url,
        "provenance_note": (
            "Source URL supplied by the user."
            if source_url
            else "Source URL was not supplied; verify and document the dataset source before presenting results."
            if mode == "real"
            else "Generated synthetic data; not a public dataset."
        ),
        "seed": seed,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "audit_columns": AUDIT_COLUMNS,
        "available_audit_columns": [
            c for c in AUDIT_COLUMNS
            if c in load_stats["available_raw_columns"]
            and c in df
            and df[c].notna().any()
            and not df[c].eq("UNK").all()
        ],
        "unavailable_audit_columns": [
            c for c in AUDIT_COLUMNS
            if c not in load_stats["available_raw_columns"]
            or c not in df
            or not df[c].notna().any()
            or df[c].eq("UNK").all()
        ],
        "unavailable_model_features": [
            feature
            for feature, raw_columns in FEATURE_SOURCE_COLUMNS.items()
            if any(raw not in load_stats["available_raw_columns"] for raw in raw_columns)
            or feature not in df
            or df[feature].isna().all()
        ],
        "excluded_raw_columns": ["address", "grade", "sub_grade"],
        "target": TARGET,
        "date_col": DATE_COL,
        "split": {
            "cutoff_date": str(cutoff.date()),
            "test_size_requested": test_size,
            "embargo_months": embargo_months,
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "train_default_rate": round(float(train[TARGET].mean()), 5),
            "test_default_rate": round(float(test[TARGET].mean()), 5),
            "train_date_range": [str(train[DATE_COL].min().date()), str(train[DATE_COL].max().date())],
            "test_date_range": [str(test[DATE_COL].min().date()), str(test[DATE_COL].max().date())],
        },
        "load_stats": load_stats,
    }

    if save:
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        train.to_parquet(TRAIN_PATH, index=False)
        test.to_parquet(TEST_PATH, index=False)
        META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        vint.to_csv(RESULTS_DIR / "vintage_summary.csv")
        logger.info("Saved: %s | %s | %s", TRAIN_PATH.relative_to(PROJECT_ROOT),
                    TEST_PATH.relative_to(PROJECT_ROOT), META_PATH.relative_to(PROJECT_ROOT))
    return train, test, meta


def load_or_prepare_data(force: bool = False, **kwargs) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Return processed ``(train, test, metadata)``; reads cached parquet files when present,
    otherwise runs :func:`prepare_data` (kwargs are forwarded). ``force=True`` re-runs it.
    """
    if not force and TRAIN_PATH.exists() and TEST_PATH.exists() and META_PATH.exists():
        train = pd.read_parquet(TRAIN_PATH)
        test = pd.read_parquet(TEST_PATH)
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        assert_no_leakage(train)
        assert_no_leakage(test)
        logger.info("Loaded cached processed data (%s train / %s test).", f"{len(train):,}", f"{len(test):,}")
        return train, test, meta
    return prepare_data(**kwargs)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare LendingClub data: chunked load, leakage drop, temporal split.")
    p.add_argument("--source", choices=["auto", "csv", "synthetic"], default="auto",
                   help="auto = real CSV if found else synthetic fallback (default).")
    p.add_argument("--csv-path", default=None, help="Path to a real LendingClub CSV (.csv or .csv.gz).")
    p.add_argument("--source-url", default=None, help="Exact public dataset URL for provenance metadata.")
    p.add_argument("--n-rows", type=int, default=50_000, help="Rows for the synthetic dataset.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for synthetic data.")
    p.add_argument("--regenerate", action="store_true", help="Force re-generation of synthetic data.")
    p.add_argument("--chunksize", type=int, default=200_000, help="Rows per chunk when reading the CSV.")
    p.add_argument("--max-rows", type=int, default=None, help="Read only the first N raw rows (dev runs).")
    p.add_argument("--test-size", type=float, default=0.2, help="Fraction of newest loans used as test.")
    p.add_argument("--cutoff-date", default=None, help="Explicit split date YYYY-MM-DD (overrides --test-size).")
    p.add_argument("--embargo-months", type=int, default=0,
                   help="Drop train loans issued within N months before the cutoff.")
    p.add_argument("--quiet", action="store_true", help="Only log warnings and errors.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = _parse_args(argv)
    setup_logging(logging.WARNING if args.quiet else logging.INFO)
    train, test, meta = prepare_data(
        source=args.source,
        csv_path=args.csv_path,
        source_url=args.source_url,
        n_rows=args.n_rows,
        seed=args.seed,
        chunksize=args.chunksize,
        test_size=args.test_size,
        cutoff_date=args.cutoff_date,
        embargo_months=args.embargo_months,
        max_rows=args.max_rows,
        regenerate=args.regenerate,
    )
    print("\n" + "=" * 72)
    print("DATA PREPARATION SUMMARY")
    print("=" * 72)
    print(f"Data mode        : {meta['data_mode']} ({meta['source_file']})")
    print(f"Leakage dropped  : {len(meta['load_stats']['leakage_columns_dropped'])} columns "
          f"(see results/leakage_audit.txt)")
    print(f"Model features   : {len(MODEL_FEATURES)} "
          f"({len(NUMERIC_FEATURES)} numeric, {len(CATEGORICAL_FEATURES)} categorical)")
    s = meta["split"]
    print(f"Temporal cutoff  : {s['cutoff_date']}")
    print(f"Train            : {s['n_train']:,} loans | default rate {s['train_default_rate']:.2%} "
          f"| {s['train_date_range'][0]} -> {s['train_date_range'][1]}")
    print(f"Test             : {s['n_test']:,} loans | default rate {s['test_default_rate']:.2%} "
          f"| {s['test_date_range'][0]} -> {s['test_date_range'][1]}")
    print("=" * 72)


if __name__ == "__main__":
    main()
