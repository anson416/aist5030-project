"""Script 02: Zero-shot evaluation for all 4 SLMs.

Runs all 4 SLMs (or a specified subset) on the three test sets with no
fine-tuning. Uses 4-bit NF4 quantization and greedy decoding.

Usage:
    python scripts/02_zero_shot_slm.py [--model MODEL] [--output_dir DIR] [--dry_run]

    --model:      short model name (default: run all 4)
    --output_dir: where to save predictions (default: results/zero_shot)
    --dry_run:    run with CPU, 5 samples only (for testing)
    --repeat:     run with prompt repetition (for comparison with finetuned SLMs)
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.inference import (
    load_model_and_tokenizer,
    run_inference_on_dataset,
)
from src.utils.helpers import (
    get_logger,
    get_project_root,
    list_model_names,
    load_jsonl,
    save_jsonl,
)

logger = get_logger("zero_shot_slm")

TEST_SETS = ["test_bigvul", "test_seceval", "test_patcheval"]


def run_model(
    model_name: str, output_dir: Path, dry_run: bool, repeat: bool = False
):
    logger.info(f"{'=' * 60}")
    logger.info(f"Model: {model_name}")
    logger.info(f"{'=' * 60}")

    root = get_project_root()
    data_dir = root / "data" / "processed"

    # Load model
    model, tokenizer = load_model_and_tokenizer(
        model_name,
        use_bfloat16=not dry_run,
        device_map="auto" if not dry_run else "cpu",
    )

    for test_name in TEST_SETS:
        data_path = data_dir / f"{test_name}.jsonl"
        if not data_path.exists():
            logger.warning(
                f"Test set not found: {data_path}. Run script 01 first."
            )
            continue

        records = load_jsonl(str(data_path))
        if dry_run:
            records = records[:5]

        logger.info(f"  Test set: {test_name} ({len(records)} samples)")

        results = run_inference_on_dataset(
            model,
            tokenizer,
            records,
            repeat=repeat,
            max_new_tokens=256 if dry_run else 1024,
            batch_size=1 if dry_run else 4,
        )

        # Save predictions
        out_path = (
            output_dir
            / f"{model_name}-{test_name}-repeat_{repeat}_zero_shot.jsonl"
        )
        save_jsonl(results, str(out_path))
        logger.info(f"  Saved → {out_path}")

    # Free GPU memory
    del model
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def main():
    parser = argparse.ArgumentParser(description="Zero-shot SLM evaluation")
    parser.add_argument(
        "--model",
        default=None,
        help=f"Model name. Choices: {list_model_names()}. Default: all",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output directory (default: results/zero_shot)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Use CPU + 5 samples per test set (for testing)",
    )
    parser.add_argument(
        "--repeat", action="store_true", help="Run with prompt repetition"
    )
    args = parser.parse_args()

    root = get_project_root()
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else root / "results" / "zero_shot"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    models = [args.model] if args.model else list_model_names()
    for model_name in models:
        run_model(
            model_name, out_dir, dry_run=args.dry_run, repeat=args.repeat
        )

    logger.info("Zero-shot SLM evaluation complete.")


if __name__ == "__main__":
    main()
