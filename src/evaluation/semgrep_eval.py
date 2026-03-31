"""Semgrep-based security evaluation: Semgrep Clean Rate."""

import json
import os
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

from src.utils.helpers import (
    LANG_EXTENSIONS,
    SEMGREP_LANG_CONFIG,
    get_logger,
    normalize_language,
)

logger = get_logger(__name__)

# Timeout per Semgrep call (seconds)
SEMGREP_TIMEOUT = 30


def _write_temp_file(code: str, ext: str) -> str:
    """Write code to a named temp file and return its path."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=ext, delete=False, encoding="utf-8"
    ) as f:
        f.write(code)
        return f.name


def _run_semgrep(file_path: str, config: str) -> Tuple[bool, List[Dict]]:
    """Run semgrep on a file and return (success, findings).

    Returns:
        (True, findings_list) on success
        (False, []) on timeout or error
    """
    cmd = [
        "semgrep",
        "--config",
        config,
        "--json",
        "--no-git-ignore",
        "--quiet",
        file_path,
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=SEMGREP_TIMEOUT,
        )
        if result.returncode not in (0, 1):
            # 0 = no findings, 1 = findings found; other codes = error
            logger.debug(
                f"Semgrep non-standard exit code {result.returncode}: {result.stderr[:200]}"
            )
            return False, []
        output = json.loads(result.stdout) if result.stdout.strip() else {}
        findings = output.get("results", [])
        return True, findings
    except subprocess.TimeoutExpired:
        logger.debug(f"Semgrep timed out on {file_path}")
        return False, []
    except FileNotFoundError:
        logger.error("semgrep not found. Install with: pip install semgrep")
        return False, []
    except json.JSONDecodeError as e:
        logger.debug(f"Semgrep JSON parse error: {e}")
        return False, []
    except Exception as e:
        logger.debug(f"Semgrep error: {e}")
        return False, []


def semgrep_clean_rate(
    before_codes: List[str],
    generated_fixes: List[str],
    languages: List[str],
    cwe_ids: Optional[List[str]] = None,
) -> Dict:
    """Compute the Semgrep Clean Rate.

    Algorithm:
    1. For each sample, run Semgrep on the original vulnerable code.
    2. If Semgrep fires on the original, run Semgrep on the generated fix.
    3. Count samples where Semgrep no longer fires after the fix.

    Clean Rate = (#fixed by Semgrep) / (#detected by Semgrep on originals)

    Returns:
        {
            "semgrep_clean_rate": float,        # main metric [0, 1]
            "semgrep_detected": int,             # # samples Semgrep detected
            "semgrep_cleaned": int,              # # samples Semgrep no longer fires
            "semgrep_total": int,                # total samples submitted
            "semgrep_skipped": int,              # samples where Semgrep errored/timed out
        }
    """
    assert len(before_codes) == len(generated_fixes) == len(languages)
    if cwe_ids is None:
        cwe_ids = [""] * len(before_codes)

    detected = 0
    cleaned = 0
    skipped = 0
    total = len(before_codes)
    tmp_files = []

    try:
        for i, (before, fix, lang_raw) in tqdm(
            enumerate(zip(before_codes, generated_fixes, languages)),
            total=total,
            desc="Semgrep Clean Rate",
        ):
            lang = normalize_language(lang_raw)
            config = SEMGREP_LANG_CONFIG.get(lang, "auto")
            ext = LANG_EXTENSIONS.get(lang, ".txt")

            # Write before code to temp file
            before_file = _write_temp_file(before or "", ext)
            tmp_files.append(before_file)

            success_before, findings_before = _run_semgrep(before_file, config)

            if not success_before:
                skipped += 1
                continue

            if not findings_before:
                # Semgrep didn't detect anything on the original — skip
                continue

            detected += 1

            # Write generated fix to temp file
            fix_file = _write_temp_file(fix or "", ext)
            tmp_files.append(fix_file)

            success_fix, findings_fix = _run_semgrep(fix_file, config)

            if not success_fix:
                skipped += 1
                continue

            if not findings_fix:
                cleaned += 1

    finally:
        # Clean up all temp files
        for f in tmp_files:
            try:
                os.unlink(f)
            except OSError:
                pass

    clean_rate = cleaned / detected if detected > 0 else 0.0

    return {
        "semgrep_clean_rate": clean_rate,
        "semgrep_detected": detected,
        "semgrep_cleaned": cleaned,
        "semgrep_total": total,
        "semgrep_skipped": skipped,
    }


def semgrep_available() -> bool:
    """Check if semgrep is installed and accessible."""
    try:
        result = subprocess.run(
            ["semgrep", "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
