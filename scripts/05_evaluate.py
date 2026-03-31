"""Script 05: Evaluate prediction files.

Scans results/ for *_predictions.jsonl and *_zero_shot.jsonl files,
computes PP / BLEU-4 / CodeBLEU / Semgrep Clean Rate, and saves a
summary CSV.

Usage:
    python scripts/05_evaluate.py [--results_dir DIR] [--dry_run] [--no_semgrep]

    --results_dir: directory with prediction files (default: results/)
    --dry_run:     evaluate only first 10 samples per file
    --no_semgrep:  skip Semgrep (faster, useful when semgrep not installed)
"""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluation.metrics import (
    compute_all_metrics,
    compute_metrics_by_language,
)
from src.evaluation.semgrep_eval import semgrep_available, semgrep_clean_rate
from src.utils.helpers import (
    get_logger,
    get_project_root,
    load_jsonl,
    normalize_language,
)

logger = get_logger("evaluate")

# SecurityEval has no reference fix — skip PP/BLEU for it
SECEVAL_NAME = "test_seceval"


def _weighted_average_metric(
    by_lang_metrics: Dict[str, Dict], lang_counts: Dict[str, int], key: str
) -> float:
    """Weighted average of a metric across language groups.

    All samples counted in ``lang_counts`` contribute to the denominator;
    if a language is missing ``key`` in its metrics dict, it is treated as 0.0.
    """
    weighted_sum = 0.0
    total = 0
    for lang, n in lang_counts.items():
        if n <= 0:
            continue
        metrics = by_lang_metrics.get(lang, {})
        value = float(metrics.get(key, 0.0))
        weighted_sum += value * n
        total += n
    return weighted_sum / total if total > 0 else 0.0


def evaluate_file(
    pred_path: Path, dry_run: bool = False, run_semgrep: bool = True
) -> Dict:
    """Evaluate a single predictions JSONL file.

    Returns a dict of metric name → value.
    """
    records = load_jsonl(str(pred_path))
    if dry_run:
        records = records[:10]

    if not records:
        logger.warning(f"Empty prediction file: {pred_path}")
        return {}

    predictions = [r.get("predicted_fix", "") for r in records]

    # Determine which test set this is from the filename
    fname = pred_path.stem
    is_seceval = SECEVAL_NAME in fname

    metrics = {}

    if not is_seceval:
        # Text-similarity metrics (requires reference fixes)
        references = [r.get("after_code", "") for r in records]
        valid = [
            (
                pred,
                ref,
                normalize_language(record.get("language", "python")),
            )
            for record, pred, ref in zip(records, predictions, references)
            if ref and ref.strip()
        ]
        if not valid:
            logger.warning(f"No valid references found in {pred_path}")
        else:
            valid_preds, valid_refs, valid_langs = zip(*valid)

            # PP/BLEU-4 are language-agnostic and should be computed corpus-wide.
            metrics.update(
                compute_all_metrics(
                    list(valid_preds),
                    list(valid_refs),
                    skip_codebleu=True,
                )
            )

            # Compute CodeBLEU per language group and aggregate by sample count.
            # PP/BLEU-4 are skipped here since they are already computed
            # corpus-wide above.
            by_lang = compute_metrics_by_language(
                list(valid_preds),
                list(valid_refs),
                list(valid_langs),
                codebleu_only=True,
            )
            lang_counts = Counter(valid_langs)
            if len(by_lang) > 1:
                logger.info(
                    "Mixed-language file detected. Language counts: "
                    + ", ".join(
                        f"{lang}={count}"
                        for lang, count in sorted(lang_counts.items())
                    )
                )

            for key in [
                "codebleu",
                "ngram_match_score",
                "weighted_ngram_match_score",
                "syntax_match_score",
                "dataflow_match_score",
            ]:
                metrics[key] = _weighted_average_metric(
                    by_lang, lang_counts, key
                )

            metrics["n_samples"] = len(valid_preds)
    else:
        metrics["pp"] = None
        metrics["bleu4"] = None
        metrics["codebleu"] = None
        metrics["n_samples"] = len(records)

    # Semgrep Clean Rate
    if run_semgrep and semgrep_available():
        before_codes = [r.get("before_code", "") for r in records]
        languages = [r.get("language", "python") for r in records]
        sg = semgrep_clean_rate(before_codes, predictions, languages)
        metrics.update(sg)
    elif run_semgrep:
        logger.warning("Semgrep not available. Skipping Semgrep metrics.")

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate all prediction files"
    )
    parser.add_argument(
        "--results_dir",
        default=None,
        help="Results directory (default: <project_root>/results)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Evaluate only first 10 samples per file",
    )
    parser.add_argument(
        "--no_semgrep", action="store_true", help="Skip Semgrep evaluation"
    )
    args = parser.parse_args()

    root = get_project_root()
    results_dir = (
        Path(args.results_dir) if args.results_dir else root / "results"
    )

    if not results_dir.exists():
        logger.error(f"Results directory not found: {results_dir}")
        sys.exit(1)

    run_semgrep = not args.no_semgrep

    # Find all prediction files recursively
    pred_files = sorted(results_dir.rglob("*_predictions.jsonl")) + sorted(
        results_dir.rglob("*_zero_shot.jsonl")
    )

    if not pred_files:
        logger.warning(f"No prediction files found in {results_dir}")
        return

    logger.info(f"Found {len(pred_files)} prediction files")

    rows = []
    for pred_path in pred_files:
        logger.info(f"Evaluating: {pred_path.relative_to(results_dir)}")
        try:
            metrics = evaluate_file(
                pred_path, dry_run=args.dry_run, run_semgrep=run_semgrep
            )
        except Exception as e:
            logger.error(f"Failed to evaluate {pred_path}: {e}")
            metrics = {}

        # Parse run info from path: results/<method>/<model>/<test>_predictions.jsonl
        parts = pred_path.relative_to(results_dir).parts
        if parts[0] == "regression":
            continue  # Skip regression and generalization results (evaluated separately in 06_regression.py and 07_generalization.py)
        row = {"file": str(pred_path.relative_to(results_dir))}

        # Try to extract method/model/test_set from path structure
        fname = pred_path.stem
        if "_zero_shot" in fname:
            parts_name = fname.replace("_zero_shot", "").split("-")
            row["model"] = parts_name[0]
            row["method"] = "zero_shot"
            row["test_set"] = parts_name[1]
            row["repeat"] = (
                "True" in parts_name[2] if len(parts_name) > 2 else False
            )
        elif "_predictions" in fname:
            parts_name = fname.replace("_predictions", "").split("-")
            row["test_set"] = parts_name[0]
            # Extract from directory structure
            if len(parts) >= 3:
                if parts[0] == "generalization":
                    row["method"] = parts[-2]
                    row["model"] = parts_name[0]
                    row["repeat"] = "unknown"
                else:
                    row["method"] = parts[-3]
                    row["model"] = parts[-2]
                    row["repeat"] = "True" in parts_name[1]
            else:
                row["method"] = "unknown"
                row["model"] = "unknown"
                row["repeat"] = "unknown"
        else:
            row["model"] = "unknown"
            row["method"] = "unknown"
            row["test_set"] = fname
            row["repeat"] = "unknown"

        row.update(metrics)
        rows.append(row)
        logger.info(
            f"  PP={metrics.get('pp', 'N/A')}, "
            f"BLEU4={metrics.get('bleu4', 'N/A')}, "
            f"CodeBLEU={metrics.get('codebleu', 'N/A')}, "
            f"Semgrep Clean Rate={metrics.get('semgrep_clean_rate', 'N/A')}"
        )

    if not rows:
        logger.warning("No results to save.")
        return

    # Save summary
    df = pd.DataFrame(rows)
    analysis_dir = results_dir / "analysis"
    analysis_dir.mkdir(exist_ok=True)

    csv_path = analysis_dir / "summary.csv"
    df.to_csv(str(csv_path), index=False)
    logger.info(f"\nSummary saved to: {csv_path}")

    # Print table
    display_cols = [
        c
        for c in [
            "model",
            "method",
            "test_set",
            "repeat",
            "pp",
            "bleu4",
            "codebleu",
            "semgrep_clean_rate",
            "n_samples",
        ]
        if c in df.columns
    ]
    print("\n" + df[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()
