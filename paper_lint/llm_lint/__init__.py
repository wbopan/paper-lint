"""Optional LLM-powered semantic enhancement module (`--llm`).

Off by default so `paper-lint` runs 100% offline for fast iterative linting.
Supports any OpenAI-compatible Chat Completions endpoint via `--base-url` / `PAPER_LINT_BASE_URL`
and `--api-key` / `PAPER_LINT_API_KEY` / `OPENAI_API_KEY`.
"""
from .checker import run_llm_checks, RULE_BATCHES

__all__ = ["run_llm_checks", "RULE_BATCHES"]
