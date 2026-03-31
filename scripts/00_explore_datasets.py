"""Script 00: Explore all dataset schemas and print examples.

Run this FIRST before any other script to verify that the field names
assumed in loaders.py match the actual HuggingFace dataset schemas.

Usage:
    conda activate aist5030
    python scripts/00_explore_datasets.py
"""

import os
import sys

from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.helpers import get_logger

logger = get_logger("explore")

N_EXAMPLES = 2  # Number of examples to print per dataset


def explore_dataset(
    name: str,
    hf_id: str,
    split: str,
    config: str = None,
    streaming: bool = False,
    max_rows: int = 5,
):
    """Load a dataset and print its schema + a few examples."""
    print("\n" + "=" * 70)
    print(f"Dataset: {name}  |  HF ID: {hf_id}  |  split={split}")
    print("=" * 70)
    try:
        kwargs = dict(split=split, cache_dir="datasets")
        if config:
            ds = load_dataset(hf_id, config, **kwargs)
        elif streaming:
            ds = load_dataset(
                hf_id, streaming=True, split=split, cache_dir="datasets"
            )
        else:
            ds = load_dataset(hf_id, **kwargs)

        # Collect examples
        examples = []
        for row in ds:
            examples.append(row)
            if len(examples) >= max_rows:
                break

        if not examples:
            print("  *** No rows found ***")
            return

        # Column names
        if hasattr(ds, "column_names"):
            cols = ds.column_names
        else:
            cols = list(examples[0].keys())
        print(f"  Columns ({len(cols)}): {cols}")

        # Dtypes (from first row)
        for col in cols:
            val = examples[0].get(col)
            dtype = type(val).__name__
            if isinstance(val, str):
                preview = repr(val[:80]) + ("..." if len(val) > 80 else "")
            elif isinstance(val, list):
                preview = f"list[{len(val)}]"
                if val and isinstance(val[0], dict):
                    preview += f" of dict with keys {list(val[0].keys())[:5]}"
            elif isinstance(val, dict):
                preview = f"dict with keys {list(val.keys())[:5]}"
            else:
                preview = repr(val)
            print(f"    {col!r:30s} ({dtype}): {preview}")

        # Print N_EXAMPLES rows
        print(f"\n  --- {N_EXAMPLES} example rows ---")
        for i, ex in enumerate(examples[:N_EXAMPLES]):
            print(f"\n  [Row {i}]")
            for col in cols:
                val = ex.get(col)
                if isinstance(val, str) and len(val) > 200:
                    val = val[:200] + "..."
                print(f"    {col!r:30s}: {val!r}")

        # Dataset size
        try:
            print(f"\n  Dataset size: {len(ds)} rows")
        except Exception:
            print("  (streaming — size unknown)")

    except Exception as e:
        print(f"  *** ERROR loading {hf_id}: {e} ***")


def main():
    print("\n" + "#" * 70)
    print("# Dataset Schema Explorer")
    print("# Review the output to confirm field names in src/data/loaders.py")
    print("#" * 70)

    # 1. CVEFixes
    explore_dataset("CVEFixes", "hitoshura25/cvefixes", split="train")

    # 2. BigVul — train, validation, test
    for split in ("train", "validation", "test"):
        explore_dataset("BigVul", "bstee615/bigvul", split=split)

    # 3. SecurityEval
    explore_dataset("SecurityEval", "s2e-lab/SecurityEval", split="train")

    # 4. PatchEval
    explore_dataset("PatchEval", "ByteDance/PatchEval", split="train")

    # 5. HumanEvalPack (Python, test split — no train split in HEP)
    # HumanEvalPack only has a 'test' split
    explore_dataset(
        "HumanEvalPack (Python)",
        "bigcode/humanevalpack",
        config="python",
        split="test",
    )

    print("\n" + "=" * 70)
    print("EXPLORATION COMPLETE")
    print(
        "If any field names differ from expected, update src/data/loaders.py"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
