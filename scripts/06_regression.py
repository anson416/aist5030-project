"""Script 06: HumanEvalPack regression check.

Tests whether fine-tuning for vulnerability repair degrades general
bug-fixing ability on HumanEvalPack Python (comparing buggy → fixed code).

Usage:
    # Zero-shot baseline (before fine-tuning):
    python scripts/06_regression.py --mode zero_shot [--model MODEL]

    # Fine-tuned model:
    python scripts/06_regression.py --mode finetuned --model MODEL --checkpoint PATH

    # Dry run:
    python scripts/06_regression.py --mode zero_shot --dry_run

Results saved to: results/regression/
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.loaders import load_humanevalpack
from src.evaluation.metrics import compute_all_metrics
from src.models.inference import (
    load_model_and_tokenizer,
    run_inference_on_dataset,
)
from src.utils.helpers import (
    get_logger,
    get_project_root,
    list_model_names,
    save_json,
    save_jsonl,
)

logger = get_logger("regression")


def run_regression(
    model_name: str,
    mode: str,
    checkpoint_path: str = None,
    dry_run: bool = False,
):
    root = get_project_root()
    out_dir = root / "results" / "regression"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load HumanEvalPack (test split only — no train split)
    records = load_humanevalpack(split="test")
    if dry_run:
        records = records[:5]
    logger.info(f"HumanEvalPack: {len(records)} samples")

    # Load model
    model, tokenizer = load_model_and_tokenizer(
        model_name,
        use_bfloat16=not dry_run,
        checkpoint_path=checkpoint_path if mode == "finetuned" else None,
        device_map="auto" if not dry_run else "cpu",
    )

    # Run inference — uses build_bugfix_messages internally (source=humanevalpack)
    results = run_inference_on_dataset(
        model,
        tokenizer,
        records,
        max_new_tokens=256 if dry_run else 1024,
        batch_size=1 if dry_run else 4,
    )

    # Compute metrics
    predictions = [r["predicted_fix"] for r in results]
    references = [r["after_code"] for r in results]
    metrics = compute_all_metrics(predictions, references, language="python")
    metrics["model"] = model_name
    metrics["mode"] = mode
    metrics["checkpoint"] = checkpoint_path or "none"

    # Save predictions + metrics
    tag = f"{model_name}_"
    if checkpoint_path is not None:
        parts = Path(checkpoint_path).parts
        tag += parts[-3]
    else:
        tag += mode
    save_jsonl(results, str(out_dir / f"{tag}_predictions.jsonl"))
    save_json(metrics, str(out_dir / f"{tag}_metrics.json"))

    logger.info(f"Regression results for {model_name} ({mode}):")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v}")

    # Free memory
    del model
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="HumanEvalPack regression check"
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["zero_shot", "finetuned"],
        help="'zero_shot' or 'finetuned'",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Model name. Default: all 4. Choices: {list_model_names()}",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to fine-tuned checkpoint (required for --mode finetuned)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Use CPU + 5 samples (for testing)",
    )
    args = parser.parse_args()

    if args.mode == "finetuned" and not args.checkpoint:
        logger.error("--checkpoint is required when --mode finetuned")
        sys.exit(1)

    models = [args.model] if args.model else list_model_names()

    for model_name in models:
        try:
            run_regression(
                model_name=model_name,
                mode=args.mode,
                checkpoint_path=args.checkpoint,
                dry_run=args.dry_run,
            )
        except Exception as e:
            logger.error(f"Regression failed for {model_name}: {e}")

    logger.info("Regression check complete.")


if __name__ == "__main__":
    main()
