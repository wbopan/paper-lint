"""paper-lint: Offline-first three-pillar academic paper linter.

Aggregates three modular deterministic linters (zero LLM required by default):
  1. figure_lint  -- Vector/pixel figure style vs 312 top-tier Oral figures + cross-figure consistency
  2. writing_lint -- 2020–2023 Oral/Spotlight text, concept-load, defensive-prose & citation statistics
  3. zlab_lint    -- Format, length/budget, layout, BibTeX & float-distance rules (zlab-guides)
Plus optional `--llm` semantic enhancement via any OpenAI-compatible Chat Completions endpoint.
"""
__version__ = "1.5.0"
