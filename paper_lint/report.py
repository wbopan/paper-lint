"""Render the unified list, with only actionable items shown by default."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

GUIDANCE = "Use these diagnostics to improve clarity, visual quality and the natural flow of a 2020–2023 top-conference paper. Never pad text, delete words mechanically or split sentences to change variance just to pass. If a warning does not fit the paper, tell the user which one and why, and leave the passage intact."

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


def render_markdown_report(result, show_all=False):
    from .checks import GOOD, IMPROVE, REVISION

    paper, coverage, verdict = result["paper"], result["coverage"], result["verdict"]
    counts = verdict["counts"]
    lines = [
        "> " + result["guidance"],
        "",
        f"# {paper['name']}",
        "",
        f"Verdict: **{verdict['status']}** · {counts[REVISION]} Needs Revision · {counts[IMPROVE]} Can Be Improved",
        "",
        f"Baseline {coverage['slice']} (n={coverage['slice_n']}) · {coverage['source_mode']}",
        "",
        f"PDF SHA256 `{paper['sha256']}`",
    ]
    if coverage.get("pillars_skipped"):
        lines += ["", "Skipped " + ", ".join(coverage["pillars_skipped"])]
    for message in verdict["errors"] + coverage.get("notes", []):
        lines += ["", message]
    if result.get("diff_prev"):
        d = result["diff_prev"]
        lines += [
            "",
            f"Previous **{d['previous']}** · Needs Revision {d['revision_delta']:+d} · Can Be Improved {d['improve_delta']:+d}",
        ]
    lines += ["", "## Checks", ""]
    for row in result["checks"]:
        if not show_all and row["status"] == GOOD:
            continue
        lines += [
            f"- **{row['status']}** · {row['title']} (`{row['id']}`)  ",
            "  " + row["value_and_range"] + "  ",
            "  " + row["why"] + "  ",
            "  " + row["where"].replace("\n", " "),
            "",
        ]
    if verdict["status"] == GOOD and not show_all:
        lines += ["All evaluated checks are Good.", ""]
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
