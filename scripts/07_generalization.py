"""Script 07: Temporal and cross-lingual generalization experiments.

Run on the best model+method determined from script 05.

Temporal generalization:
  - Train on CVEFixes pre-2022 only → evaluate on CVEFixes 2022+
  - Compare to model trained on full CVEFixes (time-mixed)

Cross-lingual generalization:
  - Train on C/C++/Java → evaluate on Python (SecurityEval)
  - Compare to model trained on all languages

Usage:
    python scripts/07_generalization.py \
        --model <best_model> \
        --method <best_method> \
        --experiment temporal|crosslingual [--dry_run]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluation.metrics import compute_all_metrics
from src.evaluation.semgrep_eval import semgrep_available, semgrep_clean_rate
from src.models.inference import (
    load_model_and_tokenizer,
    run_inference_on_dataset,
)
from src.models.training import train
from src.utils.helpers import (
    get_logger,
    get_project_root,
    load_jsonl,
    save_json,
    save_jsonl,
)

logger = get_logger("generalization")


def evaluate_predictions(results, run_semgrep=True):
    """Compute metrics on a list of result dicts."""
    predictions = [r.get("predicted_fix", "") for r in results]
    references = [r.get("after_code", "") for r in results]
    langs = [r.get("language", "python") for r in results]

    # Filter out SecurityEval (no reference)
    has_ref = [
        (p, r, lang)
        for p, r, lang in zip(predictions, references, langs)
        if r and r.strip()
    ]
    if has_ref:
        p_list, r_list, l_list = zip(*has_ref)
        from collections import Counter

        dominant_lang = Counter(l_list).most_common(1)[0][0]
        metrics = compute_all_metrics(
            list(p_list), list(r_list), language=dominant_lang
        )
    else:
        metrics = {"pp": None, "bleu4": None, "codebleu": None}

    if run_semgrep and semgrep_available():
        before_codes = [r.get("before_code", "") for r in results]
        sg = semgrep_clean_rate(before_codes, predictions, langs)
        metrics.update(sg)

    return metrics


def run_temporal(model_name: str, method: str, dry_run: bool):
    """Run temporal generalization experiment."""
    root = get_project_root()
    data_dir = root / "data" / "processed"

    temporal_train_path = data_dir / "temporal_train.jsonl"
    temporal_test_path = data_dir / "temporal_test.jsonl"
    val_path = data_dir / "val.jsonl"

    if not temporal_train_path.exists():
        logger.error("temporal_train.jsonl not found. Run script 01 first.")
        sys.exit(1)

    temporal_train = load_jsonl(str(temporal_train_path))
    temporal_test = load_jsonl(str(temporal_test_path))
    val_records = load_jsonl(str(val_path))

    if dry_run:
        temporal_train = temporal_train[:20]
        temporal_test = temporal_test[:5]
        val_records = val_records[:10]

    logger.info(
        f"Temporal: train={len(temporal_train)}, test={len(temporal_test)}"
    )

    out_dir = root / "results" / "generalization" / "temporal"
    out_dir.mkdir(parents=True, exist_ok=True)

    results_all = {}

    # Run A: pre-2022 only
    checkpoint_a = train(
        model_name=model_name,
        method=method,
        train_records=temporal_train,
        val_records=val_records,
        output_dir=str(out_dir / "pre2022"),
        dry_run=dry_run,
    )

    model_a, tok_a = load_model_and_tokenizer(
        model_name,
        use_bfloat16=not dry_run,
        checkpoint_path=checkpoint_a,
        device_map="auto" if not dry_run else "cpu",
    )
    results_a = run_inference_on_dataset(
        model_a,
        tok_a,
        temporal_test,
        max_new_tokens=256 if dry_run else 1024,
        batch_size=1 if dry_run else 4,
    )
    save_jsonl(results_a, str(out_dir / "pre2022_predictions.jsonl"))
    metrics_a = evaluate_predictions(results_a, run_semgrep=False)
    results_all["pre2022_only"] = metrics_a
    logger.info(f"Run A (pre-2022 only): {metrics_a}")
    del model_a

    # Run B: full CVEFixes (time-mixed) — use primary train set
    full_train = load_jsonl(str(data_dir / "train.jsonl"))
    if dry_run:
        full_train = full_train[:20]

    checkpoint_b = train(
        model_name=model_name,
        method=method,
        train_records=full_train,
        val_records=val_records,
        output_dir=str(out_dir / "full_timemixed"),
        dry_run=dry_run,
    )

    model_b, tok_b = load_model_and_tokenizer(
        model_name,
        use_bfloat16=not dry_run,
        checkpoint_path=checkpoint_b,
        device_map="auto" if not dry_run else "cpu",
    )
    results_b = run_inference_on_dataset(
        model_b,
        tok_b,
        temporal_test,
        max_new_tokens=256 if dry_run else 1024,
        batch_size=1 if dry_run else 4,
    )
    save_jsonl(results_b, str(out_dir / "full_timemixed_predictions.jsonl"))
    metrics_b = evaluate_predictions(results_b, run_semgrep=False)
    results_all["full_timemixed"] = metrics_b
    logger.info(f"Run B (full time-mixed): {metrics_b}")
    del model_b

    save_json(results_all, str(out_dir / "comparison.json"))
    logger.info(f"Temporal results saved to {out_dir / 'comparison.json'}")


def run_crosslingual(model_name: str, method: str, dry_run: bool):
    """Run cross-lingual generalization experiment."""
    root = get_project_root()
    data_dir = root / "data" / "processed"

    cl_train_path = data_dir / "crosslingual_train.jsonl"
    cl_test_path = data_dir / "crosslingual_test.jsonl"
    val_path = data_dir / "val.jsonl"

    if not cl_train_path.exists():
        logger.error(
            "crosslingual_train.jsonl not found. Run script 01 first."
        )
        sys.exit(1)

    cl_train = load_jsonl(str(cl_train_path))
    cl_test = load_jsonl(str(cl_test_path))
    val_records = load_jsonl(str(val_path))

    if dry_run:
        cl_train = cl_train[:20]
        cl_test = cl_test[:5]
        val_records = val_records[:10]

    logger.info(f"Cross-lingual: train={len(cl_train)}, test={len(cl_test)}")

    out_dir = root / "results" / "generalization" / "crosslingual"
    out_dir.mkdir(parents=True, exist_ok=True)

    results_all = {}

    # Run A: non-Python only training
    checkpoint_a = train(
        model_name=model_name,
        method=method,
        train_records=cl_train,
        val_records=val_records,
        output_dir=str(out_dir / "non_python"),
        dry_run=dry_run,
    )

    model_a, tok_a = load_model_and_tokenizer(
        model_name,
        use_bfloat16=not dry_run,
        checkpoint_path=checkpoint_a,
        device_map="auto" if not dry_run else "cpu",
    )
    results_a = run_inference_on_dataset(
        model_a,
        tok_a,
        cl_test,
        max_new_tokens=256 if dry_run else 1024,
        batch_size=1 if dry_run else 4,
    )
    save_jsonl(results_a, str(out_dir / "non_python_predictions.jsonl"))
    metrics_a = evaluate_predictions(results_a, run_semgrep=False)
    results_all["non_python_train"] = metrics_a
    logger.info(f"Run A (non-Python train): {metrics_a}")
    del model_a

    # Run B: all-language training
    full_train = load_jsonl(str(data_dir / "train.jsonl"))
    if dry_run:
        full_train = full_train[:20]

    checkpoint_b = train(
        model_name=model_name,
        method=method,
        train_records=full_train,
        val_records=val_records,
        output_dir=str(out_dir / "all_lang"),
        dry_run=dry_run,
    )

    model_b, tok_b = load_model_and_tokenizer(
        model_name,
        use_bfloat16=not dry_run,
        checkpoint_path=checkpoint_b,
        device_map="auto" if not dry_run else "cpu",
    )
    results_b = run_inference_on_dataset(
        model_b,
        tok_b,
        cl_test,
        max_new_tokens=256 if dry_run else 1024,
        batch_size=1 if dry_run else 4,
    )
    save_jsonl(results_b, str(out_dir / "all_lang_predictions.jsonl"))
    metrics_b = evaluate_predictions(results_b, run_semgrep=False)
    results_all["all_lang_train"] = metrics_b
    logger.info(f"Run B (all-language train): {metrics_b}")
    del model_b

    save_json(results_all, str(out_dir / "comparison.json"))
    logger.info(
        f"Cross-lingual results saved to {out_dir / 'comparison.json'}"
    )


def main():
    parser = argparse.ArgumentParser(description="Generalization experiments")
    parser.add_argument(
        "--model", required=True, help="Best model name from core experiments"
    )
    parser.add_argument(
        "--method",
        required=True,
        help="Best PEFT method from core experiments",
    )
    parser.add_argument(
        "--experiment",
        required=True,
        choices=["temporal", "crosslingual"],
        help="Which experiment to run",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Use CPU + tiny data (for testing)",
    )
    args = parser.parse_args()

    if args.experiment == "temporal":
        run_temporal(args.model, args.method, args.dry_run)
    else:
        run_crosslingual(args.model, args.method, args.dry_run)

    logger.info("Generalization experiment complete.")


if __name__ == "__main__":
    main()
