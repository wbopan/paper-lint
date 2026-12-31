# Feature Mining Guide for `paper-lint`

Most rules added to `paper-lint` after v1.4 were discovered through structured, long-horizon empirical mining rather than manual rule-writing. This guide documents the methodology, statistical admission standards, operational playbook for 6–8 hour autonomous agent runs (such as Codex / `gpt-6.3-astra` in persistent mode), and ready-to-paste prompts you can use to mine new checks for your own domain or paper drafts.

## 1. Why Naive AI Feature Mining Stalls

Asking an LLM to "list 20 AI-writing tells in academic papers" reliably fails to find high-value checks. Four failure modes show up repeatedly:

1. **Lack of scale-switching.** Human reviewers flip through a PDF across four distinct scales: whole-page visual geometry (all-full-width figures, bottom-column whitespace, multi-theme tables), document skeleton (what sections or figures are missing), cross-section concept tracking (shifting names or denominators), and micro-level typography and wording (short orphan lines, spelled-out multipliers like "fivefold"). Single-pass text scripts get stuck at one scale.
2. **Missing absence detection.** Roughly half of the strongest signals are ordinary elements that pre-2023 human papers *include* and AI-written drafts *omit*, such as explicit framing words (`result(s)`, `performance`), inline enumerations `(1)/(2)` or `(i)/(ii)`, single-column figures in two-column layouts, or plain definitions of ordinary-English terms.
3. **Same-origin blindness and premature rationalization.** When an AI agent inspects an AI-generated paper, it naturally finds all-full-width figures, dense tables, and process narration reasonable, then rationalizes differences away ("the meaning is already conveyed"). Never rationalize away systematic surface, structural, or visual divergence from pre-2023 top-venue papers.
4. **Venue and layout confounds.** Comparing two-column ACL/ICML drafts against a pooled corpus dominated by one-column NeurIPS/ICLR papers produces fake layout signals. Similarly, comparing ML/NLP drafts against Systems papers introduces domain artifacts. Always stratify by column layout (`1-col` vs `2-col`) and venue family (`ML`, `NLP`, `Systems`).

## 2. Corpus & Benchmark Design

A productive mining setup needs three cleanly separated pools:

1. **Positive Reference Pool (Strictly Pre-2023 Human Papers).** Use `data/corpus_manifest.json` (102 pre-2023 ML+NLP Oral, Spotlight, and Award papers, plus 17 pre-2023 OSDI/NSDI Systems papers, submitted before late 2022). Always report metrics separately for `2020–2022 all` and `2020–2022 two-column` (48 ML/NLP papers) when evaluating layout, figure, or table features.
2. **Aspirational Visual Pool ("Race to the Top").** Many accepted Oral papers still look visually average. For figure and page aesthetics, benchmarking only against the median Oral sets the bar too low. Curate two sharper benchmarks:
   - A visual top-tier subset of pre-2023 Oral papers selected by scanning rendered pages for clean layout, breathing room, and information-rich diagrams.
   - A personal figure inspiration gallery (for example, 100–300 hand-picked figures from top papers whose visual craft you want to match) to contrast directly against your own figures.
3. **Negative / Target Pool (External AI Papers + Your Draft Iterations).** Include both:
   - A set of external AI-generated or heavily AI-written papers (10–20 PDFs) to detect universal AI patterns.
   - Multiple historical revisions of your own manuscripts (early unlinted drafts *and* latest post-lint drafts). Including latest drafts reveals which defects still survive after fixing all existing `paper-lint` warnings.

## 3. Empirical Admission & Anti-Overfitting Standards

Before promoting any mined candidate into `paper-lint`, verify it against five gates:

1. **P10/P90 Response Criterion.** A verified, deterministic, non-confounded feature is worth keeping whenever real target drafts (early or latest) or external AI papers fall outside the pre-2023 `[P10, P90]` reference band, or hit a visual/structural pattern that is rare in pre-2023 papers. Do not discard a genuine two-column visual or table signal on your drafts merely because single-column external AI papers do not trigger it. Report universal AI separation and draft-specific separation side by side.
2. **Leave-One-Out (LOO) Calibration.** Every percentile and threshold must exclude the target PDF by SHA-256 digest when scored on reference papers, and each reference peer must be scored with itself removed.
3. **Orthogonality (`|ρ|` Deduplication).** Compute the maximum Spearman rank correlation `|ρ|` between every candidate and all existing `paper-lint` metrics (`raw_metrics` + `text_stats.comparisons`). Reject reskinned duplicates unless the new feature offers substantially sharper point localization or lower false positives.
4. **Raw-Hit & Rendered-Crop Spot Checks.** Tables and AUC numbers never replace inspecting raw hits. For every top candidate, inspect 10–15 concrete hits across reference papers, external AI papers, and target drafts:
   - For text/semantic checks: save exact verbatim quotes with page and section context.
   - For visual/layout checks: render annotated cropped PNGs proving the algorithm detects real visual geometry rather than PDF-parser noise.
   - Label automated spot checks honestly as model-verified rather than human ground truth until a human reviews them.
5. **Goodhart / Backfire Audit.** Ask what happens if an author or coding agent fixes this check naively. A good check makes the paper genuinely clearer and more publication-grade (for example, fixing occluded plot labels, swapped legend colors, ambiguous denominators, or orphan paragraph endings). Reject or re-scope checks that push authors toward telegraphic prose, defensive clutter, or dropped nuance.

Classify every tested candidate into three transparent tiers in your mining report:
- **Tier A (Ready to Ship):** high precision, non-confounded, low `|ρ|` with existing checks, actionable with concrete point localization and low Goodhart risk.
- **Tier B (Diagnostic / Exploratory):** real signal, useful for visibility or domain-specific inspection, or needs better extraction precision before shipping.
- **Tier C (Tested & Rejected):** record exact failure evidence (high false-positive rate, parser noise, venue/layout confound, or redundant with an existing metric) so future runs do not waste hours re-testing dead ends.

## 4. Operating Long-Horizon Autonomous Mining Runs

Running a single continuous 6–8 hour session with a strong autonomous coding agent (such as Codex using `gpt-6.3-astra` in persistent mode) consistently outperforms breaking the same budget into ten short requests. The long session builds shared loaders, caches intermediate extractions, follows surprising leads across waves, and falsifies its own hypotheses instead of stopping at the first ten obvious metrics.

Practical rules distilled from real 6–8 hour campaigns:

- **Give goals and authorized tools, not step-by-step algorithms.** Specify *what* gap you want uncovered, *what* inputs and tools are available (PyMuPDF, spaCy, local embeddings, an OpenAI-compatible LLM endpoint), and *what* admission standards apply. Let the agent invent representations, probes, and falsification tests.
- **Put an explicit wall-clock target inside the prompt.** Persistent coding agents typically have no native duration CLI flag. State the exact target end time and instruct the agent to check the system clock (`date`) between waves and keep iterating deeply until wrap-up time.
- **Split orthogonal frontiers into parallel tracks.** Running three focused 6-hour agents in parallel (Track 1: Visual Craft, Track 2: Reading Flow & Concept Burden, Track 3: Scientific Narrative & Subtraction) yields deeper and cleaner results than one overloaded prompt. Name sibling tracks explicitly in each prompt so they stay complementary.
- **Require durable wave checkpoints (`STATE.md`).** Have the agent append progress to `STATE.md` and `master_candidates.csv` after every wave, cache LLM and embedding calls to disk, and write a deterministic `reproduce.sh` script.
- **Enforce strict read-only boundaries.** Keep `paper-lint`, its `.venv`, reference PDFs, and manuscript repositories strictly read-only. Direct all scripts, caches, crops, and reports to a dedicated scratch directory.
- **Require timeouts and full denominators.** Every batch script and API call must have an explicit timeout, and every report must record `total / succeeded / failed / timed_out / empty` counts so silent drops cannot hide behind success-only summaries.

## 5. Ready-to-Paste Prompt Library

Replace the `<PLACEHOLDER>` paths and timestamps before launching each campaign. Each prompt is designed for a 6–8 hour persistent session (e.g., Codex `gpt-6.3-astra` persistent mode) or any comparable long-horizon coding agent.

### Track 1: Offline Text, Structure & Absence Mining (6–8h Persistent Prompt)

Use this prompt to discover deterministic offline features across prose, syntax, document structure, framing absences, and cross-section consistency without spending LLM API budget.

```text
You are running an 8-hour continuous feature-mining campaign from <START_TIME> until <END_TIME>. Wrap up and write the final verified report in the last 20 minutes.

### Goal
Discover as many genuinely new, empirically validated, non-redundant offline features as possible that separate pre-2023 human-authored top-venue ML/NLP Oral and Spotlight papers from AI-written papers (both external AI papers and iterative revisions of our own drafts).

### Why Naive Mining Stalls (Avoid These Traps)
1. Scale-switching: do not stay trapped in word-level statistics. Inspect document skeletons, section pacing, cross-section concept drift, paragraph openings/endings, table-prose interaction, and micro-level wording or punctuation habits.
2. Absence detection: systematically check what pre-2023 human papers normally INCLUDE that AI drafts OMIT (framing words, explicit comparisons, inline enumerations, plain definitions, concrete scoping).
3. Zero rationalization: never excuse a systematic lexical, structural, or stylistic divergence as "the meaning is already conveyed".
4. Stratify cleanly: report results separately for 2020-2022 all, 2020-2022 ML, 2020-2022 NLP, and 2020-2022 two-column subsets to prevent venue or layout confounds.

### Read-Only Input Assets (NEVER Modify)
- Installed paper-lint repo (inspect existing checks first to avoid duplication): <PATH_TO_PAPER_LINT> (venv: <PATH_TO_PAPER_LINT>/.venv)
- Pre-2023 reference PDFs + manifest: <PATH_TO_CORPUS_PDFS> and <PATH_TO_PAPER_LINT>/data/corpus_manifest.json
- Target drafts (early and latest iterations): <PATH_TO_TARGET_DRAFTS>
- External AI papers (negative pool): <PATH_TO_EXTERNAL_AI_PDFS>

### Output Workspace (Write Everything Here)
- Dedicated output folder: <PATH_TO_RUN_OUTPUT>

### Admission & Verification Standards
1. P10/P90 response rule: keep verified, deterministic, non-confounded features where some target drafts (early or latest) or external AI papers fall outside pre-2023 [P10, P90] (or hit a rare pre-2023 pattern). Separate universal AI signals from draft-specific signals, and explicitly flag which brand-new features STILL fire on the latest polished drafts.
2. Leave-one-out calibration: exclude each paper by PDF SHA-256 digest when computing reference distributions.
3. Orthogonality: compute max Spearman |rho| against all existing paper-lint raw metrics and comparisons. Drop reskinned duplicates.
4. Spot checks: inspect 10-15 real hits per top candidate (reference + external AI + target drafts) with exact quotes, page numbers, and sections. Note clearly that automated spot checks are not human ground truth.
5. Goodhart audit: evaluate whether fixing each check improves genuine readability or risks mechanical gaming.
6. Engineering rigor: set timeouts on all batch scripts and report full denominators (total / succeeded / failed / timed_out / empty).

### Execution Protocol
- You have full freedom over what hypotheses, parsers, spaCy/PyMuPDF probes, and falsification tests to invent.
- Check system time (`date`) regularly. After every wave, checkpoint progress to `<PATH_TO_RUN_OUTPUT>/STATE.md` and update `master_candidates.csv`. Do not stop early after finding a handful of features. Keep iterating deeply until <WRAPUP_TIME>.
- Final deliverables in `<PATH_TO_RUN_OUTPUT>/`:
  - `report.md` (executive synthesis + highlights still firing on latest drafts)
  - `tier_a_shortlist.md` (directly implementable specs with thresholds, scope, and LOO trigger rates)
  - `master_candidates.csv` (all tested candidates ranked into Tier A / Tier B / Tier C with rejection reasons)
  - `spotchecks/` (concrete verbatim evidence) and `reproduce.sh` (deterministic rerun check).
```

### Track 2: Pure Visual, Figure, Table & Layout Geometry / "Race to the Top" (6–8h Persistent Prompt)

Use this prompt to uncover purely non-textual visual, figure, table, and page-layout signals using PyMuPDF vector/drawing geometry, rendered PNG analysis, and an optional curated figure inspiration gallery.

```text
You are running a 6-hour continuous visual and layout feature-mining campaign from <START_TIME> until <END_TIME>. Wrap up and deliver the final verified report in the last 20 minutes.

### Goal (First-Glance Visual Craft: Race to the Top)
Mine as many high-signal, genuinely actionable, non-duplicate visual, figure, table, positioning, and layout features as possible, covering everything an external reviewer notices visually when flipping through a PDF before closely reading the prose.

Hard scope boundary:
- Do NOT mine word frequencies, vocabulary gaps, syntax, or rhetorical prose features.
- Focus 100% on rendered page geometry, figure aesthetics (vector primitives, color palettes, contrast, occlusion, alignment, panel structure, typography), table typography/rules/shading/density, float positioning, whitespace balance, and cross-figure/cross-table visual coherence.

Race-to-the-Top benchmark:
- Do NOT benchmark only against the median pre-2023 Oral paper, because many Oral papers look visually ordinary.
- Actively curate a top-aesthetic subset of pre-2023 Oral papers AND blend in our curated figure inspiration gallery (<PATH_TO_INSPIRATION_GALLERY>, if available) as aspirational benchmarks.
- Always control for column layout (compare two-column drafts strictly against pre-2023 two-column papers, and one-column drafts against one-column papers).

### Authorized Tools & Creative Freedom
- You have full freedom on HOW to mine: PyMuPDF vector/drawing inspection (`get_drawings`, text/font spans, clipping paths), rendered PNG image/color/edge analysis (`PIL`, `numpy`, `scipy`, `scikit-image`), visual contact sheets, and optional vision/LLM or embedding calls if configured at `<OPENAI_COMPAT_BASE_URL>`.
- Iterate deeply across the full window rather than stopping early.

### Read-Only Input Assets (NEVER Modify)
- Installed paper-lint repo (inspect existing visual, craft, and figure_lint checks first): <PATH_TO_PAPER_LINT> (venv: <PATH_TO_PAPER_LINT>/.venv)
- Pre-2023 reference PDFs + manifest: <PATH_TO_CORPUS_PDFS> and <PATH_TO_PAPER_LINT>/data/corpus_manifest.json
- Curated figure inspiration gallery (optional): <PATH_TO_INSPIRATION_GALLERY>
- Target drafts (early and latest iterations): <PATH_TO_TARGET_DRAFTS>
- External AI papers: <PATH_TO_EXTERNAL_AI_PDFS>

### Output Workspace (Write Everything Here)
- Dedicated output folder: <PATH_TO_RUN_OUTPUT>

### Verification & Deliverables
- Keep every verified, deterministic, non-confounded visual/layout feature where target drafts or external AI papers fall outside pre-2023 [P10, P90] (for matching column layout) or exhibit concrete visual defects (label occlusion, border collision, legend color swaps, clipped elements).
- Compute max Spearman |rho| against all existing paper-lint visual metrics.
- Visually render and save annotated cropped PNGs (`spotchecks/`) for every top candidate, plus side-by-side contact sheets comparing target drafts against top-tier Oral / inspiration-gallery exemplars so a human can verify the gap immediately.
- Put timeouts on all batch scripts, keep disk usage tidy (`df -h`), report full denominators (total / succeeded / failed / timed_out / empty), and checkpoint every wave to `STATE.md`.
- Final deliverables in `<PATH_TO_RUN_OUTPUT>/`: `report.md`, `ready_specs.md`, `master_visual_candidates.csv`, `triage_index.csv` (Tier A/B/C), `spotchecks/` (annotated PNGs), and `reproduce.sh`.
```

### Track 3A: Semantic Reading Experience, Concept Burden & Discourse Flow (6h Persistent Prompt)

Use this prompt when you have access to an OpenAI-compatible LLM endpoint (for example, a fast open-weights model such as DeepSeek) and/or local embeddings to mine deeper prose-level readability defects that surface heuristics miss.

```text
You are running a 6-hour persistent semantic feature-mining campaign from <START_TIME> until <END_TIME>. Wrap up and deliver final verified results in the last 20 minutes.

### Goal (Reading Experience, Concept Burden & Discourse Flow)
Mine as many high-signal, genuinely actionable, non-duplicate semantic-level features as possible for what makes a paper feel dizzying, clunky, disconnected, or AI-stitched when a human reads straight through the prose, closing the readability gap toward pre-2023 top-venue Oral papers:
- Hidden concept and terminology burden (especially ordinary-English overloaded terms, working-memory overload, missing denominators/populations, ambiguous referents, and cross-section term drift that surface acronym checks miss).
- Paragraph-level writing intent, clarity, and structure (whether the reader always knows why a paragraph exists and what claim it supports).
- Sentence and paragraph discourse flow, transitions, coherence (including Goodhart-damaged abrupt splits from prior editing), and cross-section semantic redundancy.

Stay complementary to sibling tracks: do NOT spend time on visual/figure geometry or high-level paper contribution novelty.

### Authorized Tools & Resources
- OpenAI-compatible LLM endpoint: `<OPENAI_COMPAT_BASE_URL>` with model `<MODEL_ID>` (auth via environment variable `<API_KEY_ENV_VAR>`, never print secrets). Cache all model responses on disk, use sane concurrency, and put strict timeouts on every request.
- Embedding models: freely use any local CPU embedding model or gateway embedding endpoint (cache vectors under `<PATH_TO_RUN_OUTPUT>/cache/`).
- Local NLP/PDF/statistical libraries (`PyMuPDF`, `spaCy`, `scipy`, `scikit-learn`).
- Full creative freedom on HOW: decide what representations, semantic extractors, embedding/LLM probes, and falsification tests to invent. Wherever a discovered semantic defect can be reduced to a high-precision deterministic rule, test that deterministic extractor too.

### Read-Only Input Assets (NEVER Modify)
- Installed paper-lint repo: <PATH_TO_PAPER_LINT> (venv: <PATH_TO_PAPER_LINT>/.venv)
- Pre-2023 reference PDFs + manifest: <PATH_TO_CORPUS_PDFS> and <PATH_TO_PAPER_LINT>/data/corpus_manifest.json
- Target drafts (early and latest iterations): <PATH_TO_TARGET_DRAFTS>
- External AI papers: <PATH_TO_EXTERNAL_AI_PDFS>

### Output Workspace (Write Everything Here)
- Dedicated output folder: <PATH_TO_RUN_OUTPUT>

### Verification & Deliverables
- Check system clock (`date`) regularly and keep iterating deeply until <WRAPUP_TIME>. Checkpoint every wave to `STATE.md`.
- Guard strictly against topic and era confounds (verify signals hold across domains and do not merely detect modern benchmark names or 2025/2026 vocabulary).
- Check orthogonality against existing paper-lint checks (Spearman |rho| and overlap audit).
- Report full denominators (total / succeeded / failed / timed_out / empty) for every LLM/embedding batch.
- Pair every Tier A finding with concrete verbatim excerpts from target drafts vs pre-2023 Oral papers so a human can judge the contrast directly, and audit each candidate for Goodhart backfire (especially whether fixing it harms natural prose flow).
- Final deliverables in `<PATH_TO_RUN_OUTPUT>/`: `report.md`, `tier_a_specs.md`, `master_candidates.csv`, `spotchecks/` (verbatim paired excerpts), and `reproduce.sh`.
```

### Track 3B: Scientific Narrative, Claim Rigor & Content Subtraction (6h Persistent Prompt)

Use this prompt to mine higher-level scientific storytelling, subtraction (trimming defensive bloat), claim-to-evidence alignment, and figure/table-versus-prose information division.

```text
You are running a 6-hour persistent feature-mining campaign from <START_TIME> until <END_TIME>. Wrap up and deliver final verified results in the last 20 minutes.

### Goal (Scientific Narrative, Claim Rigor & Content Subtraction)
Mine as many high-signal, genuinely actionable, non-duplicate semantic and structural features as possible that separate memorable pre-2023 top-conference Oral papers from defensive, encyclopedic AI engineering reports:
- Opening problem tension, motivation sharpness, and memorable core takeaways.
- Disciplined main-body subtraction vs defensive bloat, engineering-manual over-explanation, and appendix-worthy clutter (remember: prefer subtraction or replacing filler with an existing finding from the paper, rather than recommending extra caveats or new subsections).
- Claim-to-evidence alignment, numeric/population faithfulness, and calibrated restraint vs overclaiming.
- Substantive information division between figures/tables and surrounding prose (whether each display adds genuine insight rather than parroting prose numbers or stuffing unrelated claims).

Stay complementary to sibling tracks: do NOT spend time on pixel/layout geometry or micro-level lexical syntax.

### Authorized Tools & Resources
- OpenAI-compatible LLM endpoint: `<OPENAI_COMPAT_BASE_URL>` with model `<MODEL_ID>` (auth via environment variable `<API_KEY_ENV_VAR>`, never print secrets). Cache all responses on disk with timeouts and bounded concurrency.
- Embedding models and local Python NLP/PDF/statistical tools (`PyMuPDF`, `spaCy`, `scipy`, `scikit-learn`).
- Full creative freedom on HOW to probe, formalize, and test candidates across the full 6-hour window.

### Read-Only Input Assets (NEVER Modify)
- Installed paper-lint repo: <PATH_TO_PAPER_LINT> (venv: <PATH_TO_PAPER_LINT>/.venv)
- Pre-2023 reference PDFs + manifest: <PATH_TO_CORPUS_PDFS> and <PATH_TO_PAPER_LINT>/data/corpus_manifest.json
- Target drafts (early and latest iterations): <PATH_TO_TARGET_DRAFTS>
- External AI papers: <PATH_TO_EXTERNAL_AI_PDFS>

### Output Workspace (Write Everything Here)
- Dedicated output folder: <PATH_TO_RUN_OUTPUT>

### Verification & Deliverables
- Check system clock (`date`) regularly and checkpoint every wave to `STATE.md`.
- Enforce strict anti-bloat discipline: reject any candidate whose "fix" encourages defensive concept-stacking, hedging disclaimers, or adding redundant explanations.
- Verify orthogonality against existing paper-lint offline and `--llm` rules (`NP.1`-`NP.6`, `G.2`-`G.5`, `S.1`/`S.4`/`S.10`, `SE.1`-`SE.3`, `BL.1`-`BL.4`).
- Report full denominators (total / succeeded / failed / timed_out / empty) and pair every Tier A finding with concrete before/after passage comparisons grounded strictly in existing draft facts.
- Final deliverables in `<PATH_TO_RUN_OUTPUT>/`: `report.md`, `tier_a_specs.md`, `master_candidates.csv`, `spotchecks/` (concrete verbatim comparisons), and `reproduce.sh`.
```

### Bonus: Paper Revision Prompt (Anti-Goodhart Polishing Loop)

After running `paper-lint`, paste this prompt alongside the generated Markdown report when asking a coding agent to revise your LaTeX draft so it fixes real defects without degrading human prose flow:

```text
Review the paper-lint report below and improve the manuscript in LaTeX.

Rules:
1. Fix all confirmed errors (blocks_gate=true) and clear point-level defects first (broken cross-references, missing citation keys, orphan final lines, hyphenated endings, covered figure labels, cross-plot legend color swaps, ambiguous referents, and missing denominators).
2. Treat document-level distribution warnings as diagnostic pointers, not numerical targets. Never rewrite natural prose solely to move a percentile, never chop coherent paragraphs into telegraphic fragments, and never delete denominators, populations, or experimental nuance just to reduce word or number density.
3. Preserve all technical claims, numbers, citations, and honest limitations. Prefer subtraction or replacing filler with an existing finding from the paper rather than adding defensive boilerplate.
4. If a warning does not fit the paper (such as a legitimate UI screenshot, math proof restatement, or domain-standard term), leave it unchanged and state why in your summary.
5. Recompile the PDF and run `paper-lint <target> --compare-prev <prev.json> --out <next.md> --json <next.json>` to verify the edits resolved the targeted issues without introducing new regressions.
```

### Bonus: Blind Pairwise Audit Script (`scripts/run_blind_review.py`)

`paper-lint` also ships an anonymized pairwise comparison script (`scripts/run_blind_review.py`) that strips titles, venues, years (`2018–2026 -> [YEAR]`), and citations (`-> [CITE]`) to run blind A/B comparisons between your draft and section-matched pre-2022 Oral passages. Use blind pairwise reviews to catch holistic differences that single-paper prompts miss, then distill recurring blind-review observations into deterministic checks.

## 6. From Candidate CSV to Shipped Rule

Once a mining campaign produces a verified Tier A shortlist, promoting a candidate into `paper-lint` follows a fixed five-step engineering path:

1. **Pick the right module and priority.**
   - Distribution metrics over prose/tables/citations belong in `paper_lint/writing_lint/stats.py` (mapped in `checks.WRITING`).
   - Directional syntax, discourse, or document-integrity patterns belong in `paper_lint/patterns.py`, `discourse.py`, or `proofreading.py`.
   - Column-matched printed visual geometry checks belong in `paper_lint/visual_checks/`.
   - Independent density or printed QA extensions belong in `paper_lint/density.py`, `visual_checks/printed.py`, and `extensions.py`.
   - Point-localized reading, referent, and native-PDF craft checks belong in `paper_lint/reading.py`, `referents.py`, and `craft.py`.
   - High-precision semantic checks that cannot be made deterministic belong in `paper_lint/llm_lint/checker.py` with strict verbatim-quote grounding.
2. **Prefer `point` evidence scope.** Whenever possible, report exact page, section, paragraph, verbatim quote, or bounding-box coordinates (`evidence_scope: "point"`) rather than an opaque document-wide scalar.
3. **Calibrate LOO reference tables.** Rebuild only the affected reference file using the corresponding script under `scripts/` (`build_ref_stats.py`, `build_semantic_stats.py`, `build_patterns.py`, `build_visual_stats.py`, `build_extensions.py`, or `build_reading.py`) and verify that input exclusion by PDF digest works cleanly.
4. **Write focused regression tests.** Add positive and negative test cases (including minimal locally typeset PDFs when testing geometry/layout rules, as in `tests/test_v210.py` and `tests/test_craft.py`) so edge cases like equations, captions, appendices, and clipped figures do not regress.
5. **Check zero regressions on the reference corpus.** Run `python tests/test_paper_lint.py` (and `pytest tests/` if available), verify LOO false-positive rates on the pre-2023 reference corpus stay aligned with the intended quantile cutoff (e.g., ~10% for P90, near 0% for defect checks), and confirm `--strict` exit behavior stays unchanged unless the check is a confirmed hard error.
