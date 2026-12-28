# paper-lint

An **offline-first, three-pillar linter** for ML, NLP, and Systems academic papers (LaTeX + compiled PDF).

`paper-lint` runs **completely offline by default** in ~4–5 seconds (no API keys or LLM calls) to catch figure style defects, LaTeX/BibTeX/layout/integrity bugs, and statistical deviations from a frozen baseline of **119 pre-ChatGPT (2020–2022, submitted ≤ June 2022) NeurIPS / ICML / ICLR Oral & Spotlight, ACL / EMNLP / NAACL Award, and USENIX OSDI / NSDI** papers (61 from 2020–2021, 58 from 2022). Layer 3 uses no open-class AI word blacklist. Layer 1 (`zlab_lint`) retains a few explicit editorial word reminders, including `novel`. An optional `--llm` enhancer adds quote-verified semantic checks.

## Three-Layer Diagnostic Output & Verdict Contract

Every run opens with an explicit **Verdict** (`PASS`, `PASS_WITH_WARNINGS`, `NEEDS_REVISION`, or `INCOMPLETE`), an **Execution Coverage Contract** (source mode, `.tex`/`.bib` files expanded, pillars ran/skipped/errored, parse integrity, baseline SHA-256), and optional `--compare-prev` iteration deltas:

- **Layer 1 (Hard Deterministic Fixes)**: `zlab_lint` formatting, layout, BibTeX, TeX↔PDF integrity, and table/figure placement defects + `figure_lint` visual style, raster-wrapper, outlined-text, WCAG rendered text contrast (`FG.contrast`), diagram left-accent card bars (`FG.card_style`), and truncated dot-abbreviation checks—localized to `file.tex:line`.
- **Layer 2 (Localized Writing Hotspots)**: Concrete offending sentences, highest pre-2022 word-bigram LM surprisal sentences, repetitive `, while/whereas/yet` pivots, main-body CI/P90/p-value clutter, overloaded captions/tables, verbatim table-echo sentences, implicit novel 2-word compound concepts, core-concept naming variants (TF-IDF, zero wordlist), table row-label long parenthetical caveats, post-lint rhythm flatness advisories, and code primitives—with exact `file.tex:line` and Ctrl+F quotes.
- **Layer 3 (8-Family Pure Two-Sided Distributional Fidelity Scorecard)**: Empirical metrics evaluated purely symmetrically against the pre-2022 distribution (no hardcoded AI word blacklists and no subjective directional assumptions) across **3 severity tiers**:
  - **`EXTREME`** (`<=P2` or `>=P98`, or outside pre-2022 `[min, max]`): spotlighted at the top of Layer 3.
  - **`FAIL`** (`<P5` or `>P95` for interior distributions; `>P90` for zero-inflated `P10=0` distributions): counts toward the 8-family orthogonal pass gate.
  - **`WARN`** (`P5–P10` or `P90–P95`; `>P75` for zero-inflated): surfaced explicitly per family for polishing and drift observation.
  The gate uses the interpolated quantiles in the report. P5 and P95 are included in the passing interval with warnings, and P10 and P90 are included without warnings for interior distributions. Only failed metrics can be extreme. Midrank describes the observed rank including ties and does not set the thresholds.

Exact reference PDFs are recognized by SHA-256 regardless of filename. The CLI and `--compare` remove their own vocabulary, bigram and language model contributions before scoring against the frozen quantiles. Calibration also omits the held-out paper from the quantiles. Missing required baseline files make the corresponding enabled pillar incomplete (exit 2).

## Three Offline Pillars + Optional `--llm`

1. **`figure_lint`** — Vector + pixel visual style auditing against **312 top-tier ML Oral benchmark figures** (`paper_lint/data/figlint_features.csv`, 25 directional LOO-calibrated layout/color/typography/line metrics at exact printed width parsed from `\includegraphics`, `\resizebox`, `wrapfigure`, and multi-page PDFs), geometry-based `plot` vs `diagram` inference, raster-inside-PDF and outlined-text detection, WCAG sRGB rendered text-contrast auditing (`<3.0:1`), diagram left-accent card-bar detection, interior word/number/dot-abbreviation checks, PDF caption reconciliation, and cross-figure visual consistency. Appendix figures are audited as `INFO` only.
2. **`writing_lint`** — Pure two-sided PDF-to-PDF distributional fidelity calibrated against **119 pre-ChatGPT (2020–2022) top-venue papers** (`paper_lint/data/ref_stats.json`, `ref_vocab.json`, `ref_bigrams.json.gz`, `ref_word_lm.txt.gz`, preserving `min/P5/P10/P25/P50/P75/P90/P95/max` quantiles across 6 venue slices) organized into **8 orthogonal zero-blacklist families**:
   - **Natural language breathing room**: function-word share, within-paper densest-paragraph P10 & worst-section minimum (anti-padding), auxiliary/modal share, average word length.
   - **Number load, scoreboards & statistical clutter**: abstract/body/worst-section numeric density, `vs. / pp / X/Y / →` telemetry shorthand, decimal share, verbatim table-number echoing, main-body `95% CI / P90 / p < / ±` statistical clutter, and spelled-out fractions.
   - **Concept load, parentheticals & code primitives**: per-sentence concept units, leave-one-out implicit novel 2-word compounds (`DF=0` in 119 pre-2022 papers), parenthetical character share (scored two-sided), monospace/code leaks, hyphenated compounds, and TF-IDF core-concept pre-modifier consistency.
   - **Figure & table restraint (main body)**: caption length/numbers, interior figure words/numbers/dot-abbreviations, header dot-abbreviations, and prose-heavy table cells.
   - **Sentence rhythm, tails & local chaining**: short/long sentence balance, sentence-length & paragraph-length standard deviation (catches post-lint over-flattening), trailing tack-ons, adjacent-sentence coherence, local content-word chaining (`echo_delta_pct`: reuse in `t-1` minus `t-5`), and comma density.
   - **Pre-2022 language model & compressibility (zero wordlists)**: strict LOO smoothed pre-2022 word-bigram LM cross-entropy (`word_lm_h2`) and sentence-level surprisal variance (`word_lm_sent_sd`), sliding-window 2KB `zlib` Kolmogorov complexity proxy, lexical diversity `MATTR-100`, and triadic `X, Y, and Z` lists.
   - **Closed-class syntax, grounding & discourse**: sentence-initial `Because ...`, `without <X>` qualifiers, scholarly abbreviations (`e.g./i.e./etc./vs.`), non-exact quantifiers (`some/several/many`), `, while/whereas/yet` pivots, spatial prepositions, anaphoric pronoun openers, plain `is/are` clauses, indefinite article share, clause coordination, determiner-free sentences, and `(Appendix X).` punts.
   - **Citation depth, spread & scholarly lineage**: bibliography size, in-text citation density, zero-citation sections, `>=5`-year classic reference share, narrative vs parenthetical ratio, Related Work citation quarantine, single-section citation concentration, and `>=3x` re-citation of core anchor works.
   - *Design choices:* Zero open-class hardcoded AI word blacklists; natural discourse transitions (*"Importantly,"*, *"Notably,"*) and guiding questions are **not** penalized; large Appendices (multi-page tables, CIs, P10/P90 quantiles, robustness ablations) are **never** penalized for length or density.
3. **`zlab_lint`** — Multi-file (`\input`/`\include`/`\subfile`) deterministic checks adapted from [`zlab-princeton-internal`](https://github.com/zlab-princeton-internal/writing-guide) (CC-BY-4.0: Writing Guide & Figure Guide): TeX↔PDF freshness & overlap integrity, `.log` overfull/undefined/duplicate-label checks, section budget, exact last-page bottom-line alignment, main-body 1–2 word widow lines & hyphen-broken tails, orphan headings, hyphen ladders, paragraph line limits, straight prose quotes, missing `~` before `\ref`, wordy/hype/contraction/acronym hygiene, cited-only BibTeX audit, table font/color/spacing/vertical-line rules, and float-to-reference page distance. **Appendix scope is grammar and format only** (no length, density, or sparse-page rules).
4. **Optional `--llm` Enhancer** — Off by default. Uses any OpenAI-compatible Chat Completions endpoint (`--base-url`, `--models`, `--api-key`) with full section chunking (100% text coverage), `<untrusted_paper_content>` prompt-injection isolation, strict JSON schema validation, Ctrl+F quote grounding verification, dropped-condition / causal-leap auditing (`NP.5`), and undefined forward-reference / component naming-drift auditing (`NP.6`).

## Installation

```bash
uv venv .venv
uv pip install -e .
```

All pre-2022 reference tables (`paper_lint/data/*`) are bundled inside the package wheel.

## Usage

```bash
# Default: run all 3 offline pillars (~4-5 seconds, zero LLM calls)
paper-lint /path/to/paper_dir/ --out report.md --json report.json

# CI / agent pass-gate mode (exit 0 on PASS/PASS_WITH_WARNINGS, 1 on NEEDS_REVISION, 2 on INCOMPLETE)
paper-lint /path/to/paper_dir/ --strict --out report.md --json report.json

# Track iteration progress against a previous JSON report
paper-lint /path/to/paper_dir/ --strict --compare-prev prev.json --out report.md --json cur.json

# Compare against a venue-specific pre-2022 slice
# Choices: all | ml_nlp | systems_bench | acl_award | ml_oral_spotlight | usenix_systems
paper-lint /path/to/paper_dir/ --slice acl_award --out report.md

# Run a subset of offline pillars
paper-lint /path/to/paper_dir/ --only figure
paper-lint /path/to/paper_dir/ --only writing,zlab --slice usenix_systems

# Optional semantic LLM pass (any OpenAI-compatible API)
export PAPER_LINT_API_KEY=...
export PAPER_LINT_BASE_URL=https://api.openai.com/v1
paper-lint /path/to/paper_dir/ --llm --models gpt-4o-mini --out report.md
```

## Repository Layout

```text
paper-lint/
├── paper_lint/
│   ├── cli.py              # Unified offline-first CLI (--only, --slice, --strict, --compare-prev, --llm)
│   ├── tex_utils.py        # Multi-file \input expansion, file.tex:line locators, TeX<->PDF integrity
│   ├── pdf_parser.py       # 1-col / 2-col PDF parser (strips review margin line numbers)
│   ├── figure_lint/        # Pillar 1: 312-fig directional style lint + cross-figure consistency
│   ├── writing_lint/       # Pillar 2: pre-2022 pure two-sided distributional fidelity, word-bigram LM & 8-family scorecard
│   ├── zlab_lint/          # Pillar 3: deterministic LaTeX, BibTeX, budget & layout rules
│   ├── llm_lint/           # Optional --llm section-chunked, quote-verified semantic enhancer
│   ├── report.py           # Layered Markdown + RFC 8259 strict JSON report renderer
│   └── data/               # Bundled baselines (ref_stats.json, ref_vocab.json, ref_bigrams.json.gz, ref_word_lm.txt.gz, figlint_features.csv)
├── data/
│   ├── corpus_manifest.json    # Pre-2022 corpus provenance & download denominators
│   └── ref_papers_metrics.csv  # Per-paper pre-2022 extracted metrics
├── scripts/                # Reproducible corpus collection & baseline rebuild scripts
└── tests/                  # Regression test suite
```

## Rebuilding the Pre-2022 Baseline & Running Tests

```bash
python tests/test_paper_lint.py
# Read-only comparison using the bundled data
python scripts/build_ref_stats.py --compare DraftA=/path/to/main.pdf

# Requires local PDFs from data/corpus_manifest.json
python scripts/build_ref_stats.py --rebuild
```

Only `--rebuild` writes reference data. It requires at least 20 valid papers and checks the staged files before swapping the package data directory atomically. Rebuilding requires Linux or macOS with filesystem support for atomic directory exchange. The comparison command and the CLI reject incomplete or inconsistent baselines.

## License & Acknowledgements

Code is released under the [MIT License](LICENSE).

Deterministic formatting, citation, layout, and figure-hygiene rules in `zlab_lint` are adapted from [`zlab-princeton-internal`](https://github.com/zlab-princeton-internal/writing-guide) (`writing-guide`, `figure-guide`, `ai-paper-checking`), licensed under CC-BY-4.0.
