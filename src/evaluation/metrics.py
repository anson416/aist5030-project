"""Evaluation metrics: Perfect Prediction, BLEU-4, CodeBLEU."""

from typing import Dict, List, Tuple

from src.utils.helpers import (
    CODEBLEU_SUPPORTED,
    get_logger,
    normalize_code,
    normalize_language,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Perfect Prediction (PP)
# ---------------------------------------------------------------------------


def perfect_prediction(
    predictions: List[str], references: List[str], strip_comments: bool = True
) -> Dict:
    """Exact match after code normalization.

    Returns:
        {
            "pp": float,          # fraction of perfect predictions [0, 1]
            "pp_count": int,      # number of exact matches
            "total": int,         # total samples evaluated
        }
    """
    assert len(predictions) == len(references), (
        f"len(predictions)={len(predictions)} != len(references)={len(references)}"
    )
    total = len(predictions)
    if total == 0:
        return {"pp": 0.0, "pp_count": 0, "total": 0}

    matches = 0
    logger.info("Computing PP...")
    for pred, ref in zip(predictions, references):
        pred_norm = normalize_code(pred or "", strip_comments=strip_comments)
        ref_norm = normalize_code(ref or "", strip_comments=strip_comments)
        if pred_norm == ref_norm:
            matches += 1

    return {
        "pp": matches / total,
        "pp_count": matches,
        "total": total,
    }


# ---------------------------------------------------------------------------
# BLEU-4
# ---------------------------------------------------------------------------


def bleu4(predictions: List[str], references: List[str]) -> Dict:
    """Corpus BLEU-4 using sacrebleu.

    Returns:
        {
            "bleu4": float,   # BLEU-4 score [0, 100]
        }
    """
    try:
        import sacrebleu
    except ImportError:
        logger.error("sacrebleu not installed. Run: pip install sacrebleu")
        return {"bleu4": 0.0}

    if not predictions:
        return {"bleu4": 0.0}

    # sacrebleu expects: hypotheses list, list of reference lists
    logger.info("Computing BLEU-4...")
    result = sacrebleu.corpus_bleu(
        hypotheses=predictions,
        references=[references],
        tokenize="13a",
    )
    return {"bleu4": result.score}


# ---------------------------------------------------------------------------
# CodeBLEU
# ---------------------------------------------------------------------------


def codebleu(
    predictions: List[str],
    references: List[str],
    language: str = "python",
    weights: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
) -> Dict:
    """CodeBLEU score using the codebleu package.

    Supported languages: c, cpp, python, java, javascript, go.
    Falls back to BLEU-4 if language not supported.

    Returns:
        {
            "codebleu": float,          # overall CodeBLEU [0, 1]
            "ngram_match_score": float,
            "weighted_ngram_match_score": float,
            "syntax_match_score": float,
            "dataflow_match_score": float,
        }
    """
    try:
        from codebleu import calc_codebleu
    except ImportError:
        logger.error("codebleu not installed. Run: pip install codebleu")
        return {"codebleu": 0.0}

    lang = normalize_language(language)
    if lang not in CODEBLEU_SUPPORTED:
        logger.warning(
            f"CodeBLEU: language '{lang}' not supported; falling back to 0.0"
        )
        return {"codebleu": 0.0}

    if not predictions:
        return {"codebleu": 0.0}

    try:
        logger.info("Computing CodeBLEU...")
        result = calc_codebleu(
            references=[[r] for r in references],  # list of list of references
            predictions=predictions,
            lang=lang,
            weights=weights,
        )
        return {
            "codebleu": result.get("codebleu", 0.0),
            "ngram_match_score": result.get("ngram_match_score", 0.0),
            "weighted_ngram_match_score": result.get(
                "weighted_ngram_match_score", 0.0
            ),
            "syntax_match_score": result.get("syntax_match_score", 0.0),
            "dataflow_match_score": result.get("dataflow_match_score", 0.0),
        }
    except Exception as e:
        logger.warning(f"CodeBLEU computation failed for lang={lang}: {e}")
        return {"codebleu": 0.0}


# ---------------------------------------------------------------------------
# Aggregate all metrics for a set of predictions
# ---------------------------------------------------------------------------


def compute_all_metrics(
    predictions: List[str],
    references: List[str],
    language: str = "python",
    skip_codebleu: bool = False,
) -> Dict:
    """Compute PP, BLEU-4, and CodeBLEU for a set of predictions vs references.

    Args:
        predictions: list of model-generated fixed code strings
        references: list of ground-truth fixed code strings (same length)
        language: canonical language for CodeBLEU
        skip_codebleu: set True to skip CodeBLEU (faster, e.g. for val PP callback)

    Returns merged dict with all metric values.
    """
    results = {}
    results.update(perfect_prediction(predictions, references))
    results.update(bleu4(predictions, references))
    if not skip_codebleu:
        results.update(codebleu(predictions, references, language=language))
    return results


# ---------------------------------------------------------------------------
# Per-language metric aggregation
# ---------------------------------------------------------------------------


def compute_metrics_by_language(
    predictions: List[str],
    references: List[str],
    languages: List[str],
    codebleu_only: bool = False,
) -> Dict[str, Dict]:
    """Compute metrics separately for each language group.

    Args:
        predictions: list of model-generated fixed code strings
        references: list of ground-truth fixed code strings (same length)
        languages: list of canonical language strings (same length)
        codebleu_only: if True, skip PP and BLEU-4 and compute only CodeBLEU
            components per language (faster when PP/BLEU are already computed
            corpus-wide).

    Returns {language: metrics_dict}
    """
    from collections import defaultdict

    groups: Dict[str, Dict] = defaultdict(lambda: {"preds": [], "refs": []})
    for pred, ref, lang in zip(predictions, references, languages):
        groups[lang]["preds"].append(pred)
        groups[lang]["refs"].append(ref)

    results = {}
    for lang, grp in groups.items():
        if codebleu_only:
            results[lang] = codebleu(grp["preds"], grp["refs"], language=lang)
        else:
            results[lang] = compute_all_metrics(
                grp["preds"], grp["refs"], language=lang
            )
    return results
