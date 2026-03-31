"""Script 01: Download and preprocess all datasets.

Outputs (saved to data/processed/):
  train.jsonl             — Primary training set (CVEFixes + BigVul train)
  val.jsonl               — Validation set (BigVul validation)
  test_bigvul.jsonl       — Test set: BigVul test split
  test_seceval.jsonl      — Test set: SecurityEval
  test_patcheval.jsonl    — Test set: PatchEval
  temporal_train.jsonl    — CVEFixes pre-2022 (for temporal generalization)
  temporal_test.jsonl     — CVEFixes 2022+ (for temporal generalization)
  crosslingual_train.jsonl — Non-Python CVEFixes+BigVul (for cross-lingual exp)
  crosslingual_test.jsonl  — Python CVEFixes subset (for cross-lingual exp)

Usage:
    python scripts/01_prepare_data.py [--dry_run]
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.loaders import (
    load_bigvul,
    load_cvefixes,
    load_patcheval,
    load_securityeval,
)
from src.data.preprocessing import (
    build_train_set,
    compute_test_hashes,
    deduplicate,
    filter_records,
)
from src.data.splits import crosslingual_split, temporal_split
from src.utils.helpers import get_logger, get_project_root, save_jsonl

logger = get_logger("prepare_data")


def main():
    parser = argparse.ArgumentParser(description="Prepare all datasets")
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Use only 100 samples per dataset (fast testing)",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output directory (default: <project_root>/data/processed)",
    )
    args = parser.parse_args()

    root = get_project_root()
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else root / "data" / "processed"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    MAX = 100 if args.dry_run else None

    logger.info("=" * 60)
    logger.info("Step 1: Load test sets (to compute hashes for dedup)")
    logger.info("=" * 60)

    # --- Test sets ---
    bigvul_test = load_bigvul(split="test")
    bigvul_test = filter_records(bigvul_test, require_after=True)
    if MAX:
        bigvul_test = bigvul_test[:MAX]

    seceval_test = load_securityeval()
    if MAX:
        seceval_test = seceval_test[:MAX]

    patcheval_test = load_patcheval()
    patcheval_test = filter_records(patcheval_test, require_after=True)
    if MAX:
        patcheval_test = patcheval_test[:MAX]

    logger.info(
        f"Test sizes — BigVul: {len(bigvul_test)}, "
        f"SecurityEval: {len(seceval_test)}, PatchEval: {len(patcheval_test)}"
    )

    # Compute test hashes (for dedup against train)
    test_hashes = compute_test_hashes(bigvul_test)
    test_hashes.update(compute_test_hashes(seceval_test))
    test_hashes.update(compute_test_hashes(patcheval_test))
    logger.info(
        f"Test set hash pool: {len(test_hashes)} unique before_code hashes"
    )

    logger.info("=" * 60)
    logger.info("Step 2: Load training data")
    logger.info("=" * 60)

    cvefixes_train = load_cvefixes(split="train")
    if MAX:
        cvefixes_train = cvefixes_train[:MAX]

    bigvul_train = load_bigvul(split="train")
    if MAX:
        bigvul_train = bigvul_train[:MAX]

    logger.info("=" * 60)
    logger.info("Step 3: Load validation data")
    logger.info("=" * 60)

    bigvul_val = load_bigvul(split="validation")
    bigvul_val = filter_records(bigvul_val, require_after=True)
    if MAX:
        bigvul_val = bigvul_val[:MAX]
    # Dedup val against test
    bigvul_val, _ = deduplicate(bigvul_val, seen_hashes=test_hashes)
    logger.info(f"Validation set: {len(bigvul_val)} records")

    logger.info("=" * 60)
    logger.info(
        "Step 4: Build primary training set (dedup + remove test overlap)"
    )
    logger.info("=" * 60)

    train_records = build_train_set(
        cvefixes_records=cvefixes_train,
        bigvul_records=bigvul_train,
        test_hashes=test_hashes,
    )
    logger.info(f"Primary training set: {len(train_records)} records")

    logger.info("=" * 60)
    logger.info("Step 5: Temporal split (CVEFixes only)")
    logger.info("=" * 60)

    temporal_train, temporal_test = temporal_split(
        cvefixes_train, cutoff_year=2022
    )
    # Remove test leakage from temporal_train
    temporal_train = [
        r
        for r in temporal_train
        if r["before_code"] not in {r2["before_code"] for r2 in temporal_test}
    ]
    logger.info(
        f"Temporal split: train={len(temporal_train)}, test={len(temporal_test)}"
    )

    logger.info("=" * 60)
    logger.info("Step 6: Cross-lingual split")
    logger.info("=" * 60)

    # Combine CVEFixes + BigVul for cross-lingual
    all_train_for_cl = cvefixes_train + bigvul_train
    cl_train, cl_test = crosslingual_split(all_train_for_cl)
    # cl_test is Python records from CVEFixes/BigVul
    # SecurityEval is already Python-only, so add it to cl_test
    cl_test = cl_test + seceval_test
    # Dedup cl_test
    cl_test, _ = deduplicate(cl_test)
    logger.info(
        f"Cross-lingual split: train={len(cl_train)}, test={len(cl_test)}"
    )

    logger.info("=" * 60)
    logger.info("Step 7: Save all splits to disk")
    logger.info("=" * 60)

    splits = {
        "train": train_records,
        "val": bigvul_val,
        "test_bigvul": bigvul_test,
        "test_seceval": seceval_test,
        "test_patcheval": patcheval_test,
        "temporal_train": temporal_train,
        "temporal_test": temporal_test,
        "crosslingual_train": cl_train,
        "crosslingual_test": cl_test,
    }

    for name, records in splits.items():
        path = out_dir / f"{name}.jsonl"
        save_jsonl(records, str(path))
        logger.info(f"  Saved {len(records):6d} records → {path}")

    logger.info("=" * 60)
    logger.info("Data preparation complete!")
    logger.info(f"Output directory: {out_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
