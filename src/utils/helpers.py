"""Shared utility functions: logging, JSON I/O, code normalization."""

import hashlib
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ---------------------------------------------------------------------------
# YAML / JSON I/O
# ---------------------------------------------------------------------------


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(records: List[Dict[str, Any]], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def save_json(obj: Any, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def load_models_config() -> Dict[str, Any]:
    root = get_project_root()
    return load_yaml(str(root / "configs" / "models.yaml"))


def load_training_config() -> Dict[str, Any]:
    root = get_project_root()
    return load_yaml(str(root / "configs" / "training.yaml"))


def get_model_info(model_name: str) -> Dict[str, Any]:
    """Return the config dict for a model by its short name."""
    cfg = load_models_config()
    for m in cfg["models"]:
        if m["name"] == model_name:
            return m
    raise ValueError(
        f"Model '{model_name}' not found in configs/models.yaml. "
        f"Available: {[m['name'] for m in cfg['models']]}"
    )


def list_model_names() -> List[str]:
    cfg = load_models_config()
    return [m["name"] for m in cfg["models"]]


# ---------------------------------------------------------------------------
# Code normalization (for Perfect Prediction metric)
# ---------------------------------------------------------------------------

_SINGLE_LINE_COMMENT_PATTERNS = [
    re.compile(r"//.*$", re.MULTILINE),  # C, C++, Java, Go, JavaScript
    re.compile(r"#.*$", re.MULTILINE),  # Python, shell
]

_BLOCK_COMMENT_PATTERN = re.compile(r"/\*.*?\*/", re.DOTALL)


def normalize_code(code: str, strip_comments: bool = True) -> str:
    """Normalize code for exact-match comparison.

    Steps:
    1. Optionally strip single-line and block comments.
    2. Strip leading/trailing whitespace on each line.
    3. Remove blank lines.
    4. Join with single newlines.
    """
    if code is None:
        return ""
    code = code.strip()
    if strip_comments:
        # Remove block comments first
        code = _BLOCK_COMMENT_PATTERN.sub("", code)
        # Remove single-line comments
        for pat in _SINGLE_LINE_COMMENT_PATTERNS:
            code = pat.sub("", code)
    # Normalize per-line whitespace
    lines = [line.rstrip() for line in code.splitlines()]
    # Remove blank lines
    lines = [line for line in lines if line.strip()]
    return "\n".join(lines)


def code_hash(code: str) -> str:
    """SHA256 hash of normalized code (for deduplication)."""
    normalized = normalize_code(code, strip_comments=True)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Language normalization
# ---------------------------------------------------------------------------

# Map raw language strings → canonical names used by codebleu and semgrep
_LANG_MAP = {
    "c": "c",
    "c++": "cpp",
    "cpp": "cpp",
    "c/c++": "cpp",
    "c#": "c_sharp",
    "c-sharp": "c_sharp",
    "python": "python",
    "py": "python",
    "java": "java",
    "javascript": "javascript",
    "js": "javascript",
    "typescript": "javascript",
    "ts": "javascript",
    "go": "go",
    "golang": "go",
    "rust": "rust",
    "ruby": "ruby",
    "php": "php",
}

CODEBLEU_SUPPORTED: set[str] = {
    "python",
    "c",
    "c_sharp",
    "cpp",
    "java",
    "javascript",
    "php",
    "go",
    "ruby",
    "rust",
}

# Semgrep config per language
SEMGREP_LANG_CONFIG = {
    "c": "p/c",
    "cpp": "p/cpp",
    "python": "p/python",
    "java": "p/java",
    "javascript": "p/javascript",
    "go": "p/golang",
}

# File extensions per language (for writing temp files for Semgrep)
LANG_EXTENSIONS = {
    "c": ".c",
    "cpp": ".cpp",
    "python": ".py",
    "java": ".java",
    "javascript": ".js",
    "go": ".go",
    "rust": ".rs",
    "ruby": ".rb",
    "php": ".php",
}


def normalize_language(lang: Optional[str]) -> str:
    """Return a canonical lowercase language identifier."""
    if lang is None:
        return "unknown"
    return _LANG_MAP.get(lang.lower().strip(), lang.lower().strip())


# ---------------------------------------------------------------------------
# Output parsing: extract fixed code from model generation
# ---------------------------------------------------------------------------


def extract_fixed_code(raw_output: str, prompt: str = "") -> str:
    """Extract the fixed code from a model's raw generation.

    Strategy (in order):
    1. If output contains a fenced code block (```), return the first block's content.
    2. If output contains '### Fixed Code:' (echoed from prompt), return text after last occurrence.
    3. Return stripped raw_output as-is.
    """
    # Remove the prompt prefix if it was echoed back
    if prompt and raw_output.startswith(prompt):
        raw_output = raw_output[len(prompt) :]

    # Strategy 1: fenced code block
    fenced = re.findall(r"```(?:\w+)?\n(.*?)```", raw_output, re.DOTALL)
    if fenced:
        return fenced[0].strip()

    # Strategy 2: after last "### Fixed Code:"
    marker = "### Fixed Code:"
    idx = raw_output.rfind(marker)
    if idx != -1:
        after = raw_output[idx + len(marker) :]
        # Stop at the next "###" section header
        next_section = re.search(r"\n###", after)
        if next_section:
            after = after[: next_section.start()]
        return after.strip()

    return raw_output.strip()
