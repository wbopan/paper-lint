"""Render the unified list, including measured checks within range."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

GUIDANCE = (
    "Use these diagnostics to improve readability and presentation. "
    "Avoid edits made only to change a number, and tell the user when a warning does not fit the paper."
)

_CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _clean_text(s: str) -> str:
    return _CTRL_CHAR_RE.sub("", s)


def sanitize_for_json(obj: Any) -> Any:
    """Recursively replace float NaN / Inf with None and strip NUL/control chars for strict JSON & UTF-8 text."""
    if isinstance(obj, str):
        return _clean_text(obj)
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_json(x) for x in obj]
    if isinstance(obj, tuple):
        return [sanitize_for_json(x) for x in obj]
    return obj


def _markdown_location(value: str) -> str:
    # PDF labels may include padding. CommonMark requires non-space delimiters.
    # Preserve the original location, including its whitespace, in JSON.
    def strong(match):
        label = match[1].strip()
        return f"**{label}**" if label else ""

    # Stars in dataset names and backticks from math fonts are literal.
    value = re.sub(r"(?<!\\)`|(?<![\\*])\*(?!\*)", r"\\\g<0>", value)
    return re.sub(r"\*\*(.+?)\*\*", strong, value, flags=re.S)


def render_markdown_report(result, show_all=False):
    coverage, counts = result["coverage"], result["summary"]
    lines = [
        "> " + result["guidance"], "",
        f"# {result['paper']['name']}", "",
        f"Baseline {coverage['slice']} (n={coverage['slice_n']}) · "
        f"**{counts['high']} High Priority** · **{counts['mid']} Mid Priority** · **{counts['good']} Good**",
    ]
    for message in result["errors"] + coverage.get("notes", []):
        lines += ["", message]
    if coverage.get("pillars_skipped"):
        lines += ["", "Skipped " + ", ".join(coverage["pillars_skipped"])]
    if result.get("diff_prev", {}).get("counts"):
        delta = result["diff_prev"]["counts"]
        lines += ["", f"Change · High {delta['high']:+d} · Mid {delta['mid']:+d} · Good {delta['good']:+d}"]
    lines += ["", "## Checks", ""]
    for row in result["checks"]:
        sep = "  \n  " if row["id"] == "TB.layout_density" else " · "
        lines += [
            f"- **{row['title']}** (`{row['id']}`) · {row['priority']} · **{row['status']}**  ",
            "  Result: " + row["value_and_range"] + sep + _markdown_location(row["where"]).replace("\n", sep) + "  ",
            "  Criterion: " + row["criterion"] + "  ",
            "  Why & Suggestion: " + row["why"] + " " + row["suggestion"],
            "",
        ]
    return "\n".join(lines)


def write_reports(result: dict[str, Any], out_md: Path, out_json: Path | None = None, show_all=False) -> None:
    clean = sanitize_for_json(result)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown_report(clean, show_all), encoding="utf-8")
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
