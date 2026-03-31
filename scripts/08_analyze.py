"""Script 08: Analysis and visualization.

Generates:
  - results/analysis/main_table.csv        — main results (model x method x test set)
  - results/analysis/efficiency_plot.png   — training time vs. PP by method
  - results/analysis/cwe_breakdown.png     — PP per CWE type (top 10)
  - results/analysis/temporal_gap.png      — PP before/after temporal cutoff
  - results/analysis/regression_table.csv  — before/after fine-tuning on HumanEvalPack
  - results/analysis/ablation_table.csv    — prompt ablation comparison

Usage:
    python scripts/08_analyze.py [--results_dir DIR]
"""

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib
import pandas as pd

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.helpers import (
    get_logger,
    get_project_root,
    load_json,
    load_jsonl,
)

logger = get_logger("analyze")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def pct(val) -> str:
    """Format a [0,1] fraction as a percentage string."""
    if val is None or (isinstance(val, float) and val != val):  # NaN check
        return "—"
    return f"{float(val) * 100:.1f}%"


def bleu_str(val) -> str:
    if val is None or (isinstance(val, float) and val != val):
        return "—"
    return f"{float(val):.1f}"


# ---------------------------------------------------------------------------
# Main table
# ---------------------------------------------------------------------------


def build_main_table(results_dir: Path) -> pd.DataFrame:
    """Load summary.csv and pivot into main results table."""
    summary_path = results_dir / "analysis" / "summary.csv"
    if not summary_path.exists():
        logger.warning(
            f"summary.csv not found at {summary_path}. Run script 05 first."
        )
        return pd.DataFrame()

    df = pd.read_csv(str(summary_path))
    return df


# ---------------------------------------------------------------------------
# CWE breakdown
# ---------------------------------------------------------------------------


def compute_cwe_breakdown(
    pred_files: List[Path], top_k: int = 10
) -> pd.DataFrame:
    """Compute PP per CWE type across all prediction files."""
    from src.utils.helpers import normalize_code

    cwe_stats: Dict[str, Dict] = defaultdict(
        lambda: {"correct": 0, "total": 0}
    )

    for pred_path in pred_files:
        try:
            records = load_jsonl(str(pred_path))
        except Exception:
            continue
        for rec in records:
            cwe = rec.get("cwe_id", "") or "unknown"
            pred = rec.get("predicted_fix", "")
            ref = rec.get("after_code", "")
            if not ref:
                continue
            is_correct = normalize_code(pred) == normalize_code(ref)
            cwe_stats[cwe]["total"] += 1
            cwe_stats[cwe]["correct"] += int(is_correct)

    rows = []
    for cwe, stats in cwe_stats.items():
        if stats["total"] >= 5:  # only include CWEs with enough samples
            rows.append(
                {
                    "cwe_id": cwe,
                    "pp": stats["correct"] / stats["total"],
                    "n": stats["total"],
                }
            )
    if not rows:
        return pd.DataFrame(columns=["cwe_id", "pp", "n"])
    df = pd.DataFrame(rows).sort_values("n", ascending=False)
    return df.head(top_k)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_cwe_breakdown(df: pd.DataFrame, out_path: Path):
    if df.empty:
        logger.warning("No CWE data to plot.")
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(df["cwe_id"], df["pp"] * 100, color="steelblue")
    ax.set_xlabel("Perfect Prediction (%)")
    ax.set_title("PP per CWE Type (Top 10 by sample count)")
    ax.invert_yaxis()
    # Add count labels
    for bar, count in zip(bars, df["n"]):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"n={count}",
            va="center",
            fontsize=9,
        )
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    logger.info(f"CWE breakdown plot saved: {out_path}")


def plot_main_table_heatmap(df: pd.DataFrame, out_path: Path):
    """Heatmap of PP across model x method."""
    if df.empty or "pp" not in df.columns:
        return

    # Focus on test_bigvul (most comparable test set with PP)
    subset = df[
        df.get("test_set", pd.Series()).str.contains("bigvul", na=False)
    ].copy()
    if subset.empty:
        subset = df.copy()

    try:
        pivot = subset.pivot_table(
            index="model", columns="method", values="pp", aggfunc="mean"
        )
    except Exception as e:
        logger.warning(f"Could not pivot main table: {e}")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(
        pivot * 100,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        ax=ax,
        linewidths=0.5,
        cbar_kws={"label": "PP (%)"},
    )
    ax.set_title("Perfect Prediction (%) — Model x Method (BigVul test)")
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    logger.info(f"Main table heatmap saved: {out_path}")


def plot_temporal_gap(temporal_dir: Path, out_path: Path):
    """Bar chart comparing pre-2022-only vs. full-timemixed on temporal test."""
    comp_path = temporal_dir / "comparison.json"
    if not comp_path.exists():
        logger.warning(f"Temporal comparison not found: {comp_path}")
        return

    data = load_json(str(comp_path))
    labels, pp_vals = [], []
    for key, metrics in data.items():
        labels.append(key.replace("_", "\n"))
        pp_vals.append(float(metrics.get("pp") or 0) * 100)

    if not labels:
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, pp_vals, color=["#5B9BD5", "#ED7D31"])
    ax.set_ylabel("Perfect Prediction (%)")
    ax.set_title("Temporal Generalization: Pre-2022 vs. Full Dataset Training")
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{bar.get_height():.1f}%",
            ha="center",
        )
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    logger.info(f"Temporal gap plot saved: {out_path}")


def plot_regression(regression_dir: Path, out_path: Path):
    """Bar chart of PP before/after fine-tuning on HumanEvalPack."""
    metric_files = list(regression_dir.glob("*_metrics.json"))
    if not metric_files:
        logger.warning("No regression metric files found.")
        return

    rows = []
    for f in metric_files:
        try:
            data = load_json(str(f))
            rows.append(
                {
                    "model": data.get("model", f.stem),
                    "mode": data.get("mode", "unknown"),
                    "pp": float(data.get("pp") or 0),
                }
            )
        except Exception:
            continue

    if not rows:
        return

    df = pd.DataFrame(rows)
    try:
        pivot = df.pivot_table(index="model", columns="mode", values="pp")
    except Exception as e:
        logger.warning(f"Cannot pivot regression data: {e}")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    pivot.plot(kind="bar", ax=ax, color=["#5B9BD5", "#ED7D31"])
    ax.set_ylabel("Perfect Prediction (%)")
    ax.set_title("HumanEvalPack Regression: Before vs. After Fine-tuning")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    logger.info(f"Regression plot saved: {out_path}")


# ---------------------------------------------------------------------------
# Ablation table
# ---------------------------------------------------------------------------


def build_ablation_table(ablation_dir: Path) -> pd.DataFrame:
    abl_files = list(ablation_dir.glob("*_ablation_results.json"))
    if not abl_files:
        return pd.DataFrame()

    rows = []
    for f in abl_files:
        try:
            data = load_json(str(f))
        except Exception:
            continue
        model = f.stem.replace("_ablation_results", "")
        for test_set, conditions in data.items():
            for condition, metrics in conditions.items():
                rows.append(
                    {
                        "model": model,
                        "test_set": test_set,
                        "condition": condition,
                        "pp": metrics.get("pp"),
                        "bleu4": metrics.get("bleu4"),
                        "semgrep_clean_rate": metrics.get(
                            "semgrep_clean_rate"
                        ),
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Generate analysis tables and plots"
    )
    parser.add_argument(
        "--results_dir",
        default=None,
        help="Results directory (default: <project_root>/results)",
    )
    args = parser.parse_args()

    root = get_project_root()
    results_dir = (
        Path(args.results_dir) if args.results_dir else root / "results"
    )
    analysis_dir = results_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Building main results table")
    logger.info("=" * 60)
    main_df = build_main_table(results_dir)
    if not main_df.empty:
        # Save enhanced CSV
        main_df.to_csv(str(analysis_dir / "main_table.csv"), index=False)
        logger.info(f"Main table: {len(main_df)} rows")
        # Heatmap
        plot_main_table_heatmap(
            main_df, analysis_dir / "main_table_heatmap.png"
        )

    logger.info("=" * 60)
    logger.info("CWE breakdown analysis")
    logger.info("=" * 60)
    all_pred_files = list(results_dir.rglob("*_predictions.jsonl")) + list(
        results_dir.rglob("*_zero_shot.jsonl")
    )
    cwe_df = compute_cwe_breakdown(all_pred_files)
    if not cwe_df.empty:
        cwe_df.to_csv(str(analysis_dir / "cwe_breakdown.csv"), index=False)
        plot_cwe_breakdown(cwe_df, analysis_dir / "cwe_breakdown.png")

    logger.info("=" * 60)
    logger.info("Temporal generalization")
    logger.info("=" * 60)
    temporal_dir = results_dir / "generalization" / "temporal"
    plot_temporal_gap(temporal_dir, analysis_dir / "temporal_gap.png")

    logger.info("=" * 60)
    logger.info("Regression analysis")
    logger.info("=" * 60)
    regression_dir = results_dir / "regression"
    plot_regression(regression_dir, analysis_dir / "regression.png")

    if not main_df.empty:
        print("\n=== Main Results ===")
        display_cols = [
            c
            for c in [
                "model",
                "method",
                "test_set",
                "pp",
                "bleu4",
                "codebleu",
                "semgrep_clean_rate",
            ]
            if c in main_df.columns
        ]
        print(main_df[display_cols].to_string(index=False))

    logger.info(f"\nAll analysis outputs saved to: {analysis_dir}")


if __name__ == "__main__":
    main()
