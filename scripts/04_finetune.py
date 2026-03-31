"""Script 04: Fine-tune a model with LoRA, QLoRA, or OFT.

Usage:
    # Single run:
    python scripts/04_finetune.py --model qwen25_coder_7b --method lora

    # All 12 runs (4 models x 3 methods):
    python scripts/04_finetune.py --run_all

    # Dry run (CPU, tiny data, for testing):
    python scripts/04_finetune.py --model qwen25_coder_7b --method lora --dry_run

After training, the best checkpoint is saved to:
    results/<method>/<model_name>/best_model/

Then the script automatically runs evaluation on all test sets and saves
predictions to:
    results/<method>/<model_name>/<test_name>_predictions.jsonl
"""

import argparse
import os
import sys
from importlib import metadata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.inference import (
    load_model_and_tokenizer,
    run_inference_on_dataset,
)
from src.models.training import train
from src.utils.helpers import (
    get_logger,
    get_project_root,
    list_model_names,
    load_jsonl,
    save_jsonl,
)

logger = get_logger("finetune")

TEST_SETS = ["test_bigvul", "test_seceval", "test_patcheval"]
METHODS = ["lora", "qlora", "oft"]


def _require_min_version(package: str, minimum: str):
    from packaging.version import Version

    try:
        installed = metadata.version(package)
    except metadata.PackageNotFoundError:
        logger.error(f"Missing dependency: {package} (requires >= {minimum})")
        sys.exit(1)

    if Version(installed) < Version(minimum):
        logger.error(
            f"Unsupported {package} version: {installed}. Requires >= {minimum}."
        )
        sys.exit(1)


def validate_training_stack():
    """Validate package versions required by the current SFT training path."""
    # Ensure transformers meets the minimum version allowed by requirements.txt.
    _require_min_version("transformers", "4.44.0")

    # Ensure trl is installed, but do not enforce a stricter version than
    # requirements.txt (which currently leaves trl unbounded).
    try:
        metadata.version("trl")
    except metadata.PackageNotFoundError:
        logger.error(
            "Missing dependency: trl (please install it to run training)."
        )
        sys.exit(1)


def run_single(model_name: str, method: str, dry_run: bool):
    root = get_project_root()
    data_dir = root / "data" / "processed"
    output_dir = root / "results" / method / model_name

    logger.info(f"Fine-tuning: model={model_name}, method={method}")

    # Load data
    train_path = data_dir / "train.jsonl"
    val_path = data_dir / "val.jsonl"
    if not train_path.exists() or not val_path.exists():
        logger.error("Training data not found. Run script 01 first.")
        sys.exit(1)

    train_records = load_jsonl(str(train_path))
    val_records = load_jsonl(str(val_path))
    logger.info(f"Train: {len(train_records)}, Val: {len(val_records)}")

    # Fine-tune
    best_model_dir = train(
        model_name=model_name,
        method=method,
        train_records=train_records,
        val_records=val_records,
        output_dir=str(output_dir),
        dry_run=dry_run,
    )

    logger.info(f"Training done. Best model: {best_model_dir}")

    # Post-training evaluation on all test sets
    logger.info("Running post-training evaluation on test sets...")
    model, tokenizer = load_model_and_tokenizer(
        model_name,
        use_bfloat16=not dry_run,
        checkpoint_path=best_model_dir,
        device_map="auto" if not dry_run else "cpu",
    )

    for test_name in TEST_SETS:
        test_path = data_dir / f"{test_name}.jsonl"
        if not test_path.exists():
            logger.warning(f"Test set not found: {test_path}")
            continue
        records = load_jsonl(str(test_path))
        if dry_run:
            records = records[:5]

        for repeat in [False, True]:
            results = run_inference_on_dataset(
                model,
                tokenizer,
                records,
                repeat=repeat,
                max_new_tokens=256 if dry_run else 1024,
                batch_size=1 if dry_run else 4,
            )
            out_path = (
                output_dir / f"{test_name}-repeat_{repeat}_predictions.jsonl"
            )
            save_jsonl(results, str(out_path))
            logger.info(f"  Saved {len(results)} predictions → {out_path}")

    # Free memory
    del model
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def main():
    validate_training_stack()

    parser = argparse.ArgumentParser(
        description="Fine-tune SLMs for vulnerability repair"
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Model name. Choices: {list_model_names()}",
    )
    parser.add_argument(
        "--method", default=None, help=f"PEFT method. Choices: {METHODS}"
    )
    parser.add_argument(
        "--run_all",
        action="store_true",
        help="Run all combinations sequentially",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Use CPU + tiny data (for testing)",
    )
    args = parser.parse_args()

    if args.run_all:
        for model_name in list_model_names():
            for method in METHODS:
                try:
                    run_single(model_name, method, dry_run=args.dry_run)
                except Exception as e:
                    logger.error(
                        f"FAILED: model={model_name}, method={method}: {e}"
                    )
    else:
        if not args.model:
            logger.error(f"--model is required. Choices: {list_model_names()}")
            sys.exit(1)
        if not args.method:
            logger.error(f"--method is required. Choices: {METHODS}")
            sys.exit(1)
        run_single(args.model, args.method, dry_run=args.dry_run)

    logger.info("Fine-tuning complete.")


if __name__ == "__main__":
    main()
