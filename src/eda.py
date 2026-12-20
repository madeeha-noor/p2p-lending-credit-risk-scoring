"""Exploratory summaries and plots for the prepared LendingClub dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd

from src.data_prep import DATE_COL, MODEL_FEATURES, TARGET

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
SUMMARY_PATH = RESULTS_DIR / "eda_summary.csv"
PLOT_PATH = RESULTS_DIR / "eda_overview.png"


def build_eda_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return missingness and distribution summaries without identifiers or excluded fields."""
    rows = []
    for column in [*MODEL_FEATURES, TARGET]:
        if column not in df:
            continue
        series = df[column]
        row = {
            "feature": column,
            "data_type": str(series.dtype),
            "rows": int(len(series)),
            "missing_count": int(series.isna().sum()),
            "missing_percent": float(series.isna().mean() * 100) if len(series) else 0.0,
            "unique_values": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series):
            row.update(
                {
                    "mean": float(series.mean()) if series.notna().any() else None,
                    "median": float(series.median()) if series.notna().any() else None,
                    "min": float(series.min()) if series.notna().any() else None,
                    "max": float(series.max()) if series.notna().any() else None,
                }
            )
        else:
            row.update({"mean": None, "median": None, "min": None, "max": None})
        rows.append(row)
    return pd.DataFrame(rows)


def run_eda(
    df: pd.DataFrame,
    save: bool = True,
    summary_path: Optional[Path] = None,
    plot_path: Optional[Path] = None,
) -> tuple[pd.DataFrame, Optional[Path]]:
    """Create the feature-summary CSV and target/vintage overview plot."""
    required = {TARGET, DATE_COL}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"EDA input is missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("EDA input is empty.")

    summary = build_eda_summary(df)
    if not save:
        return summary, None

    summary_path = summary_path or SUMMARY_PATH
    plot_path = plot_path or PLOT_PATH
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=140)
    counts = df[TARGET].value_counts().reindex([0, 1], fill_value=0)
    axes[0].bar(["Fully paid", "Defaulted"], counts.to_numpy(), color=["#4c9f70", "#d95f5f"])
    axes[0].set_title("Resolved loan outcomes")
    axes[0].set_ylabel("Loans")
    axes[0].ticklabel_format(axis="y", style="plain")

    by_year = df.groupby(df[DATE_COL].dt.year)[TARGET].agg(["size", "mean"])
    axes[1].plot(by_year.index, by_year["mean"], marker="o", color="#3b6ea5")
    axes[1].set_title("Observed default rate by issue year")
    axes[1].set_xlabel("Issue year")
    axes[1].set_ylabel("Default rate")
    axes[1].set_ylim(0, min(1.0, max(0.1, float(by_year["mean"].max()) * 1.2)))
    axes[1].grid(True, linestyle=":", alpha=0.5)

    fig.suptitle("Exploratory overview — resolved loans only", fontweight="bold")
    fig.tight_layout()
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)
    return summary, plot_path


def main() -> None:
    train_path = PROJECT_ROOT / "data" / "processed" / "train.parquet"
    test_path = PROJECT_ROOT / "data" / "processed" / "test.parquet"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("Run `python -m src.data_prep` before generating EDA.")
    df = pd.concat([pd.read_parquet(train_path), pd.read_parquet(test_path)], ignore_index=True)
    summary, plot = run_eda(df)
    print(f"EDA summary saved: {SUMMARY_PATH.relative_to(PROJECT_ROOT)}")
    print(f"EDA overview saved: {plot.relative_to(PROJECT_ROOT)}")
    print(f"Rows summarized: {len(df):,}; observed default rate: {df[TARGET].mean():.2%}")


if __name__ == "__main__":
    main()
