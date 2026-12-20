"""One-command orchestration for preparation, EDA, modeling, and fairness reporting."""

from __future__ import annotations

import argparse
import logging
from typing import Optional

import pandas as pd

from src.data_prep import prepare_data, setup_logging
from src.eda import run_eda
from src.scoring_fairness import run_scoring_fairness
from src.train_evaluate import train_and_evaluate

logger = logging.getLogger("p2p.pipeline")


def run_pipeline(
    source: str = "csv",
    csv_path: Optional[str] = None,
    source_url: Optional[str] = None,
    max_rows: Optional[int] = None,
    chunksize: int = 100_000,
    test_size: float = 0.2,
    seed: int = 42,
) -> dict:
    """Run every project stage; public CSV is the default, synthetic is opt-in."""
    train, test, metadata = prepare_data(
        source=source,
        csv_path=csv_path,
        source_url=source_url,
        max_rows=max_rows,
        chunksize=chunksize,
        test_size=test_size,
        seed=seed,
        save=True,
    )
    run_eda(pd.concat([train, test], ignore_index=True))
    comparison, artifacts = train_and_evaluate(
        seed=seed,
        force_prep=False,
        data_source=source,
        save=True,
    )
    fairness = run_scoring_fairness(save=True)

    logger.info(
        "Pipeline complete | mode=%s | source=%s | train=%s | test=%s",
        metadata["data_mode"],
        metadata.get("source_url") or metadata["source_file"],
        f"{len(train):,}",
        f"{len(test):,}",
    )
    return {
        "metadata": metadata,
        "comparison": comparison,
        "artifacts": artifacts,
        "fairness": fairness,
    }


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run data preparation, EDA, model evaluation, and fairness reporting."
    )
    parser.add_argument(
        "--source",
        choices=["csv", "synthetic"],
        default="csv",
        help="Use a real CSV by default; synthetic data must be explicitly requested.",
    )
    parser.add_argument("--csv-path", help="Path to the source CSV or CSV.GZ file.")
    parser.add_argument("--source-url", help="Exact source URL for provenance metadata.")
    parser.add_argument("--max-rows", type=int, help="Optional row cap for a development run.")
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = _parse_args(argv)
    setup_logging(logging.WARNING if args.quiet else logging.INFO)
    result = run_pipeline(
        source=args.source,
        csv_path=args.csv_path,
        source_url=args.source_url,
        max_rows=args.max_rows,
        chunksize=args.chunksize,
        test_size=args.test_size,
        seed=args.seed,
    )
    print(f"Data mode: {result['metadata']['data_mode']}")
    print(f"Source file: {result['metadata']['source_file']}")
    print(f"Source URL: {result['metadata'].get('source_url') or 'NOT RECORDED'}")
    print(f"Training rows: {result['metadata']['split']['n_train']:,}")
    print(f"Test rows: {result['metadata']['split']['n_test']:,}")
    print("Outputs: results/eda_summary.csv, results/model_comparison.csv,")
    print("         results/fairness_metrics.csv, models/, data/processed/")


if __name__ == "__main__":
    main()
