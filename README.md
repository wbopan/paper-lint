# paper-lint 2.1.0

> Use these diagnostics to improve readability and presentation. Avoid edits made only to change a number, and tell the user when a warning does not fit the paper.

`paper-lint` is an offline-first diagnostic linter for ML, NLP, and Systems research papers. It checks a compiled PDF (and optional LaTeX source, bibliography, and figure files) across prose, syntax, layout, micro-typography, tables, and printed figures, then compares the paper against a frozen reference corpus of 149 top-venue ML/NLP Oral, Spotlight, and Award papers from 2020–2023 (with an optional 22-paper OSDI/NSDI Systems slice).

All default checks run locally with no API keys or network access. An optional `--llm` mode adds quote-verified semantic review through any OpenAI-compatible endpoint.

## Core Design Principles

- **Empirically calibrated, not hand-waved.** Statistical thresholds come from real 2020–2023 Oral, Spotlight, and Award papers using leave-one-out (LOO) quantile distributions by PDF digest. Checks sensitive to post-2022 LLM adoption (framing terms, dependency patterns, compound density, and printed visual geometry) calibrate strictly against the pre-2023 (2020–2022) subset.
- **Flat, transparent reporting.** Every check appears in one flat list ordered by severity and priority (`High Priority`, `Mid Priority`, `Good`), with no opaque composite score. Each row shows the observed measurement, concrete evidence location, exact reference criterion, reason, and suggested action.
- **Main-body calibration, full-manuscript spot checks.** Distribution metrics and page-limit checks stay scoped to the main body (excluding acknowledgments, references, and appendices). Point-level defect and readability checks inspect the abstract, main text, post-conclusion sections, and appendices so errors in supplemental material are surfaced as well.
- **Advisory by default, strict only on confirmed errors.** `--strict` exits `1` only for confirmed hard defects (`blocks_gate: true`), such as unresolved cross-references, missing citation keys, duplicate prose, LaTeX compiler errors, or exceeding an explicit `--page-limit`. Statistical outliers and visual/layout hints remain advisory.

## Installation

`paper-lint` requires Python 3.10 or newer. Installation includes `spaCy` (`>=3.8,<3.9`) and pins the `en_core_web_sm` 3.8.0 English model wheel from the official spaCy release.

With `uv` (recommended):

```bash
uv venv
uv pip install -e .
source .venv/bin/activate
```

With standard `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Notes on offline environments:
- An offline install requires the Python dependencies and the `en_core_web_sm-3.8.0` wheel in your package cache.
- If the spaCy model is missing at runtime, `paper-lint` exits `2` with instructions to restore it via `python -m spacy download en_core_web_sm`.

## Quick Start

Run on a single compiled PDF (enables text, spaCy, layout, table, and printed figure checks):

```bash
paper-lint manuscript.pdf --out review.md --json review.json
```

Run on a paper project directory containing `main.pdf`, `main.tex`, `.bib`, and figure sources (adds exact `.tex` line locators, citation/cross-reference integrity, and vector/source figure audits):

```bash
paper-lint manuscript/ --out review.md --json review.json
```

Common workflows:

```bash
# Gate CI or pre-submission builds on confirmed defects only, calibrated against ML venues
paper-lint manuscript/ --strict --slice ml

# Check an 8-page ACL submission with venue-matched figure typography
paper-lint manuscript/ --slice nlp --venue ACL --page-limit 8

# Track progress across editing rounds
paper-lint manuscript/ --compare-prev review.json --out next.md --json next.json

# Explicit TeX/Bib paths when filenames differ from main.tex
paper-lint build/draft.pdf --tex src/paper.tex --bib refs/custom.bib

# Narrow a run to specific pillars (local spaCy checks always run)
paper-lint manuscript/ --only writing,zlab
paper-lint manuscript/ --only figure
paper-lint manuscript/ --no-figlint
```

## CLI Reference

```text
paper-lint [options] target
```

`target` can be either a paper directory (auto-detecting `main.pdf` or `paper.pdf` and the root `.tex` file) or a direct path to a compiled `.pdf`.

| Option | Default | Description |
|---|---|---|
| `--version` | n/a | Print `paper-lint 2.1.0` and exit. |
| `--page-limit N` | unset | Enforce `N` as the maximum last page of main text. Exceeding `N` triggers confirmed `IN.page_limit` (blocks `--strict`). Also tightens `SUB.1` final-page column budget checks. |
| `--venue {ICML,NeurIPS,ICLR,ACL,EMNLP,NAACL}` | auto | Compare printed figure typography against a specific conference venue. |
| `--slice` / `--domain` | `all` | Reference subgroup for primary percentile comparison: `all` (alias `ai_ml`), `ml`, `nlp` (alias `acl_award`), `iclr_oral`, `two_col_ai`, `systems`, `all_venues`. |
| `--name NAME` | auto | Override the paper title shown in reports. |
| `--tex PATH` | auto | Explicit path to the root `.tex` file. |
| `--bib PATH` | auto | Explicit path to the `.bib` file. |
| `--only PILLARS` | all | Comma-separated subset of `figure,writing,zlab`. Local spaCy checks always run. |
| `--no-figlint` | off | Skip the `figure` pillar (`figure_lint`, printed visual checks, and table layout checks). |
| `--out PATH` | stdout | Write the Markdown diagnostic report to `PATH`. If neither `--out` nor `--json` is given, Markdown prints to stdout. |
| `--json PATH` | unset | Write the strict JSON report (no `NaN`/`Inf`) to `PATH`. |
| `--compare-prev PATH` | unset | Compare counts and raw metric deltas against a previous `--json` report. |
| `--strict` | off | Exit `1` if any check with `blocks_gate: true` fails. Advisory warnings still exit `0`. |
| `--all` | on | Compatibility flag. All checks are visible by default. |
| `--llm` | off | Enable optional quote-verified semantic review via an OpenAI-compatible chat completions API. |
| `--llm-supplement` | off | Requires `--llm`. Include bounded post-conclusion and appendix passages (up to 24,000 chars prose + 24,000 chars appendix tables) in general review. |
| `--models MODELS` | env / `gpt-4o-mini` | Comma-separated model IDs for `--llm`. |
| `--base-url URL` | env | OpenAI-compatible API base URL for `--llm`. |
| `--api-key KEY` | env | API key for `--llm`. |

### Exit Codes

| Code | Meaning |
|---|---|
| `0` | Completed run with no fatal errors (and no `blocks_gate` defects when `--strict` is set). |
| `1` | `--strict` was passed and at least one confirmed error (`blocks_gate: true`) was detected. |
| `2` | Invalid inputs, missing `--tex`/`--bib`, stale PDF/TeX mismatch, missing spaCy model, invalid baseline, or parse/LLM error. |

### Environment Variables (Optional `--llm` Mode)

Only `--llm` sends manuscript text over the network. Review destination URLs and permissions before enabling it.

- `PAPER_LINT_BASE_URL` and `PAPER_LINT_API_KEY`: preferred pair for custom/self-hosted endpoints. If `PAPER_LINT_API_KEY` is set without `PAPER_LINT_BASE_URL` (or `--base-url`), `paper-lint` refuses to send the key to the default OpenAI URL.
- `PAPER_LINT_MODEL`: default model ID when `--models` is not passed (falls back to `gpt-4o-mini`).
- `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`): standard fallback if `PAPER_LINT_API_KEY` is not set.

## Reading & Interpreting Reports

### Priority, Status, and Evidence Scope

Every report summarizes checks into three counts that sum to the total flat list: **High Priority**, **Mid Priority**, and **Good**.

- **High Priority** covers confirmed submission errors, core language/clarity distributions, key figure legibility checks (`FG.contrast`, `FG.font_size`, `FG.text_overload`), non-person transitive verbs (`spacy_inanim_trans_pct`), high-impact visual/layout geometry checks, and first-occurrence paragraph-ending/page-budget alerts (`LA.1a`, `LA.1b`, `SUB.1`).
- **Mid Priority** covers all other advisory checks.
- **Good** lists measured checks that fall inside their calibrated reference band or pass with zero hits.

Each JSON check includes an `evidence_scope` field so readers and coding agents know how to act on it:
- `point`: exact page, section, paragraph number, verbatim quote, figure, or table location. Paragraph numbers restart within each section on each page.
- `section_attribution`: section-level frequencies or deviations relative to the paper's own baseline (plus lowest-cohesion paragraphs via adjacent-sentence TF-IDF similarity).
- `document`: whole-paper distribution compared against the selected reference slice.

### Quantile Bands (Writing Checks)

The 38 writing check groups report the strongest applicable underlying metric (134 metrics in total). Core structure, abstract, pacing, cohesion, clause, overload, caption, and spaCy verb checks use a tighter `[P15, P85]` band. Vocabulary, rhythm, and composition checks use `[P10, P90]`. Let `L` and `U` denote those lower and upper bounds:

| Status | Two-sided metric | Upper-only metric |
|---|---|---|
| **Good** | `L` through `U` | At most `U` |
| **Can Be Improved** | `P5` to below `L`, or above `U` to `P95` | Above `U` to `P95` |
| **Needs Revision** | Below `P5` or above `P95` | Above `P95` |

Upper-only signals (such as numeric bursts, concept overload, or contrastive frames) never penalize low values. Comparisons are evaluated on observed values against reference quantiles (ties can make a displayed percentile differ slightly from a cutoff).

### Advisory Caveats

A warning is a place to inspect, not an automatic verdict:
- **Raster figures and UI screenshots** can trigger vector/font/contrast caveats when labels are baked into pixels or cropped tightly. Inspect them visually at printed size rather than redrawing genuine screenshots.
- **PDF text extraction** can split hyphenated words across spans, miss rotated labels, or misclassify non-standard section headings.
- **Appendix repetition and math proofs** can legitimately restate theorems or baseline setups from the main text.
- **JSON output** includes `summary`, `checks`, `errors`, `guidance`, `coverage`, `raw_metrics`, `paper.sha256`, `text_stats.comparisons`, and (when `--compare-prev` is used) `diff_prev`.

### Iterative Paper-Polishing Loop

1. Run `paper-lint manuscript/ --out r1.md --json r1.json --page-limit 8` (add `--slice nlp` or `--slice ml` as appropriate).
2. Fix confirmed errors (`blocks_gate: true`) and clear High-Priority point defects first (`LA.1a`, `LA.1b`, `SUB.1`, `FG.font_size`, `FG.contrast`, `FG.covered`, `FG.legend_swap`, `REF.denominator`, `TERM.variant_drift`).
3. Review document-level outliers in context, fixing only genuine clarity, density, or layout problems.
4. Recompile the PDF and run `paper-lint manuscript/ --compare-prev r1.json --out r2.md --json r2.json` to verify improvements without introducing regressions (such as choppy paragraphs or dropped denominators).

If you use a coding agent to revise a draft from a `paper-lint` report, paste this guardrail prompt alongside the report:

```text
Review the paper-lint report below and improve the manuscript in LaTeX.
Rules:
1. Fix all confirmed errors (blocks_gate=true) and genuine point-level defects first (orphan endings, hyphenated tails, covered labels, legend color swaps, ambiguous referents, broken references).
2. Treat distribution warnings as diagnostic pointers, not numerical targets. Never rewrite natural prose solely to nudge a percentile, never chop coherent paragraphs into telegraphic fragments, and never drop denominators, populations, or experimental nuance just to lower word or number density.
3. Keep all technical claims, numbers, and citations faithful to the draft. If a warning does not fit the paper (for example, a legitimate UI screenshot or standard domain term), leave it unchanged and explain why in your summary.
4. After editing, recompile the PDF and run `paper-lint ... --compare-prev <prev.json>` to confirm the fix did not introduce new defects.
```

## Check Taxonomy (`v2.1.0`)

Counts below reflect checks implemented in `paper_lint/`. Exact row counts in a single run depend on whether LaTeX/figure sources are provided and whether a paper has measurable elements (such as tables, footnotes, or multi-panel vector plots).

| Family | Module(s) | Scope | Highlights & Exact Scope |
|---|---|---|---|
| **Core writing & readability** | `writing_lint/`, `checks.py` | **38** groups (**134** metrics) | Word LM entropy (`word_lm_h2`), vocab surprisal, MATTR-100, compression ratio, unseen bigrams, function words, clause structure, transitions, sentence/paragraph rhythm, numeric density & bursts, concept overload, code/emphasis/parentheticals, captions, table dimensions/spacing/color, citation patterns & bibliography mix, prose-table echo. |
| **Local `spaCy` syntax** | `semantic_lint/` | **4** checks (always on) | Non-person transitive verbs (`spacy_inanim_trans_pct`, High), passive voice (`spacy_passive_pct`), verb lemma diversity (`spacy_verb_mattr50`), and 4+ component caption noun stacks (`semantic_caption_noun_stack`). |
| **Patterns, discourse & proofreading** | `patterns.py`, `discourse.py`, `proofreading.py` | **30** checks (16 v1.5 + 14 v1.6) | Reader cues, common-noun subjects, 1,000-arc dependency coverage (`arc.cli_1000_pre_peer_missing`), explicit examples vs inline lists, clause openers, common-word coverage, parallel contribution formulas, italic peaks, caption voice, cross-page link leaks (`click.main_leak`), repeated author calls (`call.double`), unreferenced displays, uncited eval prose, duplicate numeric table rows (`tvec.both_same_rounded_any`), duplicate arXiv IDs (`bsig.dup_arxiv`). |
| **Sections, framing & local labels** | `sections.py`, `framing.py`, `local.py` | **14** checks | Section balance (`SEC.balance`), conclusion pacing (`SEC.conclusion`), Related Work distinct cites (`SEC.rw_distinct_cites`), footnote footprint (`SEC.footnotes`), 2020–2022 framing word absences (`LEX.pre2023_missing`), spelled-out multipliers (`LEX.spelled_fold`), rare modern adverbs (`LEX.modern_overused`), abstract framing (`LEX.abstract_framing`), combined closing headings (`SEC.heading_style`), two-word naming share, rarest names, page-local phrase bursts, long table-row parentheses, printed figure font scale (`FG.font_size`). |
| **Printed visual geometry** | `visual_checks/` | **27** checks (column-matched) | Calibrated separately on pre-2023 1-col (54) vs 2-col (48) papers: bold sans subpanels, open L-axes, multi-panel share, tall/squashed subplots (`FG.tall_subplot`, `FG.squashed_subplot`), gray vector strokes/text, paragraph height uniformity, zero post-p.1 footnotes, stacked top floats, abstract bold, text-dominated/yes-no/tiny full-width/italic-subheader/mono tables, heavy header rules, header width overhang, forward page-turn float placement, panel area ratio & ink spread, palette drift & chroma balance, panel-to-caption font gap, bidirectional vector arrows, heading gap drift & right-margin width. |
| **Compound density & printed QA** | `extensions.py`, `density.py`, `visual_checks/printed.py` | **13** checks (2 text + 11 visual) | Adjacent-sentence distinct hyphenated modifiers (`distinct_hyp2`, High), body noun compounds (`body_nn100`), narrow full-width table bands (`TB.narrow_fill`, High), neighboring-plot axis-label clearance (`rail.foreign`), caption length scatter (`fit.f_scatter`), wide-float runs (`seq.wide`), lightness steps (`sw.pale_steps`), inline emphasis width (`inline.weight`), adjacent figure/table stacks (`place.mix_run`), header rule seam (`seam.optical`), caption-to-figure height (`cap.figure_height`), review line-number collisions (`review.collision`, High), wrapped-link extra click regions (`route.third`). |
| **Table & figure craft** | `visuals.py`, `table_layout.py`, `craft.py` | **8** checks | Two-column all-full-width figures (`FG.full_width_only`), multi-theme tables (`TB.multi_theme`), metric label consistency (`TERM.label_consistency`), table placement/area/ink density (`TB.layout_density`), plus v2.0 native-PDF craft checks: cross-plot legend color swaps (`FG.legend_swap`), occluded labels/markers (`FG.covered`), glyph-frame border collisions (`FG.border`), and short-tail table cell reflow hints (`TB.reflow`). |
| **Reading flow & referents** | `reading.py`, `referents.py` | **7** checks (v2.0) | Consecutive novel-noun lists in abstracts (`RD.abstract`), intro/related-work parallel passages (`RD.parallel`), intro closing evaluation previews (`RD.preview`), repeated adjective-pair appraisal (`RD.praise`), main-vs-appendix label drift (`TERM.variant_drift`), ambiguous relative clauses (`REF.relative`), and competing percentage denominators (`REF.denominator`). |
| **Source figures** | `figure_lint/` | **15** checks | Source vector/raster artwork audits benchmarked against a 312-figure style reference: contrast `<4.5:1` (`FG.contrast`), minimum font size, card-style strips, aspect ratio, font family/outline/invisible text, vector coverage, raster-wrapped PDFs, blank figures, word/number/abbreviation density, and cross-figure consistency. |
| **Layout, micro-typography & integrity** | `zlab_lint/`, `layout.py`, `cli.py` | Rule-based (emit on hit) | Confirmed hard gates (`IN.compile`, `IN.page_limit`, `IN.duplicate_prose`, `IN.invalid_cites`, `AP.4`, `C.7`), plus v2.1 micro-typography & page budget (`LA.1a` short final lines, `LA.1b` hyphenated endings, `LA.1c` single-line spillover, `LA.4` 4+ hyphenation ladders, `SUB.1` final-page column fill), float rhythm (`LY.float_rhythm`), page widows (`LY.page_widow`), dangling cites (`LY.dangling_cite`), paragraph length (`S.2`), wordy/promotional phrasing (`L.1`, `L.2`), acronym definitions (`L.9`), text-only pages (`FG.5`), and table/figure pale-accent shading (`FG.8`). |
| **Optional semantic LLM review** | `llm_lint/` | **24** rules (5 batches, off by default) | Narrative progression & claim-evidence alignment (`NP.1`–`NP.6`), story & conflict (`G.2`, `G.3`, `S.4`, `S.10`), semantic entropy & main-vs-appendix boundary (`G.5`, `S.1`, `SE.1`–`SE.3`), concept load/verbs/tails/flow (`G.1-term`, `AI.verb`, `AI.tail`, `AI.mod`, `L.4-flow`), and blind-distilled AI tells (`BL.1`–`BL.4`). Enforces `<untrusted_paper_content>` isolation, programmatic verbatim quote checks, and impossible-rounding filtering. |

### Key `v2.1` Micro-Typography & Scope Details

- **`LA.1a` (Short final lines, High, advisory):** inspects the abstract, main text, post-conclusion sections, appendices, figure/table captions, and marked footnotes. For blocks of at least 3 lines, flags 1–2 word final lines or 3-word lines strictly below 30% of local line width.
- **`LA.1b` (Hyphenated endings, High, advisory):** flags words hyphen-split onto 1–2 word final lines (including 2-line prose paragraphs, and captions/footnotes of 3+ lines).
- **`SUB.1` (Final page usage, High/Mid, advisory):** measures how far the last main-text page reaches down each column relative to interior pages (including trailing captioned figures/tables, excluding closing sections, references, and appendices). With `--page-limit`, unused full pages or fill below 80% get High priority, 80% to below 98% gets Mid, and 98%+ on both measures gets Good. Without `--page-limit`, reviews gaps of at least 2.5 lines or fill below 80% on papers with a bibliography and at least 4 main-text pages.
- **`--llm-supplement`:** extends `--llm` general review with up to 24,000 characters of complete post-conclusion/appendix paragraphs and 24,000 characters of appendix tables, recording exact included and omitted blocks in JSON coverage.

## Reference Corpus & Slices

The bundled reference corpus is documented in [data/corpus_manifest.json](data/corpus_manifest.json) (171 verified papers total). The default ML/NLP sample contains **149 papers** (102 from 2020–2022 and 47 from 2023). Systems venues (22 OSDI/NSDI papers) are excluded by default and available via `--slice systems` or `--slice all_venues`.

| `--slice` | Venues | Total | 2020–2022 | 2023 |
|---|---|---:|---:|---:|
| `all` (default), `ai_ml` | NeurIPS, ICML, ICLR, ACL, EMNLP, NAACL | 149 | 102 | 47 |
| `ml` | NeurIPS (50), ICML (37), ICLR (28) | 115 | 78 | 37 |
| `nlp`, `acl_award` | ACL (23), EMNLP (4), NAACL (7) | 34 | 24 | 10 |
| `iclr_oral` | ICLR (28) | 28 | 18 | 10 |
| `two_col_ai` | ICML (37), ACL (23), EMNLP (4), NAACL (7) | 71 | 48 | 23 |
| `systems` | OSDI (13), NSDI (9) | 22 | 17 | 5 |
| `all_venues` | All 8 venues | 171 | 119 | 52 |

All slices share the 149-paper vocabulary, language model, naming reference, layout thresholds, and page-local phrase counts. Printed visual geometry checks match your paper's detected column layout against the pre-2023 pool (54 one-column and 48 two-column ML/NLP papers). Source figure style checks compare against a separate curated reference of 312 figures.

## Feature Mining & Extending `paper-lint`

Most checks in `paper-lint` v1.5 through v2.1 were not brainstormed by hand. They were discovered through **long-horizon empirical feature-mining campaigns** comparing pre-2023 top-venue Oral papers (plus a curated top-aesthetic visual gallery) against external AI-written papers and iterative revisions of real drafts.

The core workflow:
1. **Separate orthogonal tracks:** run independent mining tracks for (a) offline text, structure, and absence signals, (b) pure visual, figure, table, and layout geometry ("Race to the Top" against top-aesthetic Orals and hand-picked figures), and (c) semantic readability, concept burden, and scientific narrative using an OpenAI-compatible LLM and embeddings.
2. **Apply empirical admission criteria:** keep any verified, non-confounded feature where real drafts or external AI papers fall outside the pre-2023 `[P10, P90]` band (or hit a rare pre-2023 pattern), verify leave-one-out calibration and low Spearman `|ρ|` correlation against existing checks, inspect raw text/PNG-crop hits, and audit for Goodhart backfire before shipping.
3. **Run 6–8 hour persistent autonomous campaigns:** using a long-horizon coding agent such as Codex (`gpt-6.3-astra` in persistent mode), give clear goals, read-only input assets, authorized tools, and an explicit wall-clock target rather than micromanaging algorithms.

See the complete methodology, operational lessons, and ready-to-paste prompt library in **[docs/feature-mining.md](docs/feature-mining.md)**.

## Rebuilding Reference Baselines & Testing

Run the unit and regression test suite:

```bash
python tests/test_paper_lint.py
```

If `pytest` is installed in your environment, you can also run the full test directory (`tests/test_budget.py`, `tests/test_craft.py`, `tests/test_editorial.py`, `tests/test_reading.py`, `tests/test_referents.py`, `tests/test_tails.py`, `tests/test_v210.py`):

```bash
pytest tests/
```

Compare a draft directly against the reference corpus or across venue slices (read-only):

```bash
python scripts/build_ref_stats.py --compare Draft=manuscript.pdf
python scripts/analyze_subgroups.py --target Draft=manuscript/
```

Rebuild frozen reference data from local manifest PDFs (requires the 171 PDFs listed in `data/corpus_manifest.json`):

```bash
python scripts/build_ref_stats.py --rebuild
nice -n 10 python scripts/build_semantic_stats.py --rebuild
python scripts/build_patterns.py
python scripts/build_visual_stats.py
python scripts/build_extensions.py density
python scripts/build_extensions.py printed
python scripts/build_reading.py path/to/corpus_pdfs
```

Notes:
- Running `scripts/build_semantic_stats.py` without `--rebuild` regenerates semantic distributions from the frozen CSV files in `data/`.
- The shipped `ref_reading.json` was built with Python 3.12, PyMuPDF, and spaCy 3.8.7. Different parser versions can shift extracted text slightly.
- Build a distributable wheel offline with `uv build --wheel --offline`.

## License & Acknowledgements

Code is released under the [MIT License](LICENSE).

Deterministic formatting, citation, layout, and figure-hygiene rules in `zlab_lint` are adapted from [`zlab-princeton-internal`](https://github.com/zlab-princeton-internal/writing-guide) (`writing-guide`, `figure-guide`, `ai-paper-checking`), licensed under CC-BY-4.0.
