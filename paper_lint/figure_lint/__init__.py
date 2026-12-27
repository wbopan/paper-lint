"""Pillar 1: Figure Lint (self-contained figlint engine + cross-figure consistency + zlab Figure Guide)."""
from .checker import run_figlint_on_paper, lint_one_figure_pdf, extract_tex_figures

__all__ = ["run_figlint_on_paper", "lint_one_figure_pdf", "extract_tex_figures"]
