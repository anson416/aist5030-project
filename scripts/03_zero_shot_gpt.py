"""Script 03: Zero-shot evaluation for GPT-5.4 (upper bound).

Requires the environment variable CA_API_KEY3 to be set.

Usage:
    export CA_API_KEY3=<your_key>
    python scripts/03_zero_shot_gpt.py [--output_dir DIR] [--dry_run]

    --dry_run: use 3 samples only (for testing)
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.inference import run_gpt_inference_on_dataset
from src.utils.helpers import (
    get_logger,
    get_project_root,
    load_jsonl,
    save_jsonl,
)

logger = get_logger("zero_shot_gpt")

TEST_SETS = ["test_bigvul", "test_seceval", "test_patcheval"]


def main():
    parser = argparse.ArgumentParser(description="Zero-shot GPT evaluation")
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output directory (default: results/zero_shot)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Use 3 samples per test set (for testing)",
    )
    args = parser.parse_args()

    # Check API key
    api_key = os.environ.get("CA_API_KEY3", "")
    if not api_key and not args.dry_run:
        logger.error("CA_API_KEY3 environment variable not set.")
        logger.error("Run: export CA_API_KEY3=<your_api_key>")
        sys.exit(1)

    if args.dry_run and not api_key:
        logger.info("DRY RUN with no API key: setting dummy key")
        os.environ["CA_API_KEY3"] = "dummy-key-for-dry-run"

    root = get_project_root()
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else root / "results" / "zero_shot"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = root / "data" / "processed"

    for test_name in TEST_SETS:
        data_path = data_dir / f"{test_name}.jsonl"
        if not data_path.exists():
            logger.warning(
                f"Test set not found: {data_path}. Run script 01 first."
            )
            continue

        records = load_jsonl(str(data_path))
        if args.dry_run:
            records = records[:3]

        logger.info(f"Test set: {test_name} ({len(records)} samples)")

        if args.dry_run:
            # Simulate output without actually calling the API
            results = []
            for rec in records:
                out = dict(rec)
                out["raw_output"] = (
                    "# [DRY RUN — no API call made]\nreturn fixed_code"
                )
                out["predicted_fix"] = "return fixed_code"
                results.append(out)
        else:
            results = run_gpt_inference_on_dataset(
                records, repeat=False, max_tokens=1024
            )

        out_path = out_dir / f"gpt-{test_name}_zero_shot.jsonl"
        save_jsonl(results, str(out_path))
        logger.info(f"Saved → {out_path}")

    logger.info("GPT zero-shot evaluation complete.")


if __name__ == "__main__":
    main()
