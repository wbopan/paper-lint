# paper-lint 2.1.0

> Use these diagnostics to improve readability and presentation. Avoid edits made only to change a number, and tell the user when a warning does not fit the paper.

Run locally on a compiled PDF or a paper directory. A directory with the root LaTeX file, bibliography and figure sources enables source locations, citation checks and individual graphic audits. A PDF alone supports text, layout and printed figure checks. Installation includes spaCy and its small English pipeline. Default checks run locally without API keys or network access.

```bash
uv venv
uv pip install -e .
source .venv/bin/activate
paper-lint manuscript.pdf --out review.md --json review.json
paper-lint manuscript/ --strict --slice ml
paper-lint manuscript/ --slice nlp --venue ACL --page-limit 8
paper-lint manuscript/ --compare-prev review.json --json next.json
```

Use `--tex` and `--bib` to select files explicitly. Use `--only writing,zlab`, `--only figure` or `--no-figlint` for narrower runs. Coverage is included in the report. Only `--llm` sends manuscript passages to a configured chat completions endpoint. Review the destination and permissions before enabling it.

## Local review in 2.1

Local checks cover the abstract, main text, closing sections and appendices. The report lists all detected locations. Source and printed figure warnings remain advisory in both zones. Repeated prose involving supplemental material deserves review because proofs can restate earlier results. Page limits and main-text distributions keep their original scope. Captions and table cells participate in selected checks. PDF extraction can miss raster text and misclassify section boundaries.

Table color counts heavy fills with a channel below 0.80 or a channel spread above 0.15. Its historical comparison includes all tints. FG.8 also flags three or more pale accents with a spread of at least 0.05. Both checks ignore marks under 7 pt high. LA.4 reports runs of four or more consecutive hyphenated lines.

Add `--llm-supplement` alongside `--llm` to send bounded closing and appendix evidence for general review. This includes up to 24,000 characters of complete paragraphs and another 24,000 characters of appendix tables. Coverage records included and omitted blocks. The story and display-specific passes retain their original scope.

Short final lines and hyphenated endings now receive High priority from the first occurrence. These layout checks remain advisory under `--strict`.

* `LA.1a` lists short endings in the abstract, main text, post-conclusion sections, appendix, figure and table captions, and marked footnotes. For blocks of at least three lines it flags one or two words, or three words strictly below 30% of the local line width. The width estimate uses the smaller of the preceding line and the median of up to three preceding lines. Paragraph numbers count paragraphs ending on that page in that section. Isolated citations and single lines carried over a page break have separate checks.
* `LA.1b` lists words split onto one- or two-word endings, including two-line prose paragraphs. Captions and footnotes require at least three lines. Both checks are advisory. They look for sentence punctuation and adjacent prose to reduce false positives from equations, tables, lists and code. PDF extraction can miss unpunctuated endings or fragmented captions.
* `SUB.1` measures how far the last main-text page reaches down each column relative to the interior pages. A trailing captioned figure or table counts toward the page limit even on a page without prose. Closing sections, references and appendices are excluded. Page fill is the mean across columns. With `--page-limit`, the check assigns High priority if a full page is unused or either measure falls below 80%. A fill of 80% to below 98% receives Mid priority. Both measurements must reach 98% for Good. Only exceeding the specified page limit triggers `IN.page_limit`.
* Without a page limit, the check assumes no missing pages. It reviews gaps of at least 2.5 lines or page fill below 80% on papers with a detected bibliography and at least four main-text pages. When references or closing sections share that page, it limits the suggestion to Mid priority because the remaining space may already be occupied.

## Local review in 2.0

These suggestions have Mid priority and never block `--strict`. A hit is a place to look, not a judgment that the text or artwork is wrong.

* `TERM.variant_drift` pairs main and appendix labels using shared contexts or compound table names. `REF.relative` and `REF.denominator` show competing readings side by side. Check both passages before changing a noun or a population. No previous draft is required.
* `RD.abstract` locates consecutive lists of newly introduced modified nouns. `RD.parallel` compares ordered sentence pairs in the introduction and related work. `RD.preview` locates repeated evaluation previews or a paper-type summary near the end of the introduction. `RD.praise` marks repeated adjective pairs. Keep distinctions that matter. The P90 values describe the selected reference slice and exclude the input by digest. Rebuild the separate reference with `python scripts/build_reading.py path/to/corpus_pdfs` using the 171 manifest PDFs. The shipped table used Python 3.12, PyMuPDF 2.3 and spaCy 3.8.7. Other parser versions can change the extracted text.
* `FG.legend_swap` compares matched legend entries across plots. `FG.covered` replays drawing operations to verify that a later object hides a marker or label. `FG.border` checks printed glyphs against colored frames. `TB.reflow` suggests alternative breaks for a short last line in a table cell. These checks rely on native PDF objects. Raster artwork, rotated text and complex pages can escape detection.

## Optional model review

Set `PAPER_LINT_BASE_URL`, `PAPER_LINT_API_KEY` and `PAPER_LINT_MODEL` before using `--llm`. The model receives extracted text, including selectable figure labels and table cells. It does not see an image of the plot. Treat document content and generated suggestions as untrusted.

The story pass reads the abstract, introduction and conclusion together. S.4 and S.10 require quotations from the corresponding detected sections. Display review groups each caption with its extracted content and full referring paragraphs. NP.3 requires a quotation of existing prose and a reason to change it. The only allowed actions are a single deletion or a quoted replacement. Replacement wording must be copied from the caption or cells, retaining signs, units and operators, and absent from the linked prose. Numeric excerpts must match a complete source sentence, cell or full passage. When NP.5 references a table or a number found in the extracted cells, check the original row and column before drawing a conclusion. Numeric checks can reject an impossible rounded count in a proposed percentage, but cannot identify the correct denominator. The JSON `llm` object records prepared context, successful batches, retries, filtered findings and verified quotations. A matched quotation alone cannot verify an interpretation.

## Reading a report

Each JSON check has an `evidence_scope`. The same evidence appears in Markdown and in `where`. Point checks highlight locations in the extracted text. Section attribution reports frequencies or section values. Document distributions show the overall measurement and reference band. Section deviations are measured against the paper's own value. Paragraph numbers restart within each section on each page. For both sentence connection checks, the lowest-cohesion paragraphs use adjacent-sentence TF-IDF similarity. Raw examples in JSON remain available for inspection.

The summary counts **High Priority** and **Mid Priority** findings, then **Good** checks. The three counts add up to the length of the flat list. High covers confirmed errors, core language and clarity features, key visual readability checks and the transitive verb check for non-person subjects. Mid covers the remaining features. Every result includes the feature name and ID, priority, measurement and location, criterion, status, explanation and suggestion. All reported checks are visible by default. Counts depend on the available measurements and source files. Rules that only emit locations for individual defects add a row when they find one. The compatibility flag `--all` shows the same list.

The 38 writing features each show the strongest applicable measurement. The criterion on each row gives the exact band. Abstract length and numbers, section pacing, selected function-word, cohesion, clause, overload and caption measurements, verb variety and transitive verbs with non-person subjects use P15–P85. Vocabulary, rhythm and composition retain P10–P90. The table uses L and U for those lower and upper bounds.

| Status | Two-sided measurement | Upper-only measurement |
|---|---|---|
| Good | L through U | At most U |
| Can Be Improved | P5 through below L, or above U through P95 | Above U through P95 |
| Needs Revision | Below P5 or above P95 | Above P95 |

Numeric bursts, concept overload, marked contrasts and other upper-only signals never penalize low values. Comparisons use the observed value against the reference quantiles. Ties can make the displayed percentile differ from a cutoff. Local checks state their own criteria.

A completed run exits 0 by default. `--strict` exits 1 only for confirmed errors such as unresolved references, missing citation keys, repeated prose, compiler errors in a current log or a main-text page beyond an explicit `--page-limit`. Statistical outliers, rasterized figures and estimated page spillover are advisory. Missing inputs, stale PDFs, invalid baselines and parse failures exit 2.

JSON includes `summary.high`, `summary.mid`, `summary.good`, `checks`, `errors`, `guidance`, `raw_metrics`, the PDF hash and the underlying measurements in `text_stats.comparisons`. Only a check with `blocks_gate` set to true triggers strict exit 1. Use `--compare-prev` to compare counts and raw measurements across drafts.

## Reading the pattern checks

The 30 pattern checks are advisory. Their distributions use the selected slice, leaving out the same PDF by digest. The default caption-pronoun check uses the 2020–22 subset because the pooled P10 is zero. Directional checks use the indicated tail only, with equality inside the band. A zero denominator or an unavailable text layer can make a measurement inapplicable. Local events show how many eligible peers exhibit the same pattern. A rare style choice does not establish an error or identify an author.

Reader cues include attention requests, modal observations, statements of visibility, reader directives and pointers to supporting material. Each eligible sentence counts once even when families overlap. The subject check counts preceding common-noun subjects of lexical verbs among preceding active subjects of verbs and auxiliaries. The example check compares explicit examples and reformulations with inline lists. These measurements share the local language pass and use the [published expressions](paper_lint/data/expressions.json).

Other checks cover clause openings, comma followed by *so*, common word coverage over all 1,850-word windows, three parallel contribution openings, italic emphasis and caption pronouns. PDF checks cover figure placement, first-page captions above the abstract in two-column papers, lettered panel headings, ambiguous short version labels, numeric packing and descriptions of emphasis in tables. Native labels and estimated cell boundaries can miss rasterized or split text. The cross-page citation check requires a named destination, fragments on both sides of a page break and at least half a figure or table box under the link. Verify the clickable area in a PDF viewer.

Version 1.6 adds 14 checks. Their default reference consists of 102 papers from 2020–22. Other slices use their own papers. The dependency coverage check averages over all contiguous windows of 1,000 eligible arcs, weighting each type by its prevalence in peer windows. Types distinguish the head and dependent parts of speech, direction and dependency label. Each comparison excludes the target PDF, and each peer score also excludes that peer. The report lists frequent peer types missing throughout the target.

The prose checks cover lexical *have* or *has* with a right object, comparison and continuity cues outside theoretical discussion, sentence-initial figure mentions, shared openings between abstract sentences and introduction paragraphs, subjects with *every*, modal choice, possibility cues and reporting phrases around numbered appendix mentions. Shared openings ignore citations, common lead-ins and leading method names, with line-break repairs supported by the same document. The subject and framing diagnostics also show the longest consecutive run in a paragraph and the placement of *result(s)* in evaluation prose.

Five events prompt manual review. These are adjacent repeated author names, multiple numbered main displays without any detected reference in the PDF, evaluation prose without a detected citation, identical nonconstant numeric rows across tables or labels, and repeated arXiv identifiers across extracted entries. Equation references include named, contextual and link-backed calls, including appendix pages. Table comparison requires complete extracted numeric rows and preserves percent units. The parser can miss broken cells, labels or citations. Reused baselines and names shared by a dataset and an author can be legitimate.

## Reference sample

The 149 selected papers from 2020–2023 include oral, spotlight and award papers. The [manifest](data/corpus_manifest.json) records selection tiers, venues and PDF provenance. Venue membership determines each slice. The default sample excludes Systems venues. Ten ICLR papers use preprint versions.

| `--slice` | Venues | Papers |
|---|---|---:|
| `all` (default), `ai_ml` | All six venues | 149 |
| `ml` | NeurIPS, ICML, ICLR | 115 |
| `nlp`, `acl_award` | ACL, EMNLP, NAACL | 34 |
| `iclr_oral` | ICLR | 28 |
| `two_col_ai` | ICML, ACL, EMNLP, NAACL | 71 |
| `systems` | OSDI, NSDI | 22 |
| `all_venues` | All eight venues | 171 |

The last two slices are optional comparisons. All slices use the same 149-paper vocabulary, language model, naming reference, layout thresholds and phrase counts. Systems papers are scored as external texts against that model.

Names come from headings, emphasized terms, table rows and selectable diagram text. The two-word share is compared with all 149 papers. Rare names are ranked by mean word surprisal in these naming slots with a reference paper's own counts removed. Rarity alone is descriptive. A separate check quotes two- and three-word function phrases or transitions repeated at least four times on one page. It filters out phrases that meet this condition in at least 5% of the 149 reference papers and shows the rarest remaining phrases first, with page numbers and counts.

Printed figures include minimum text, character-weighted median type size relative to body text, percentiles and font counts in raw JSON. Set `--venue` to compare with one conference. Otherwise the tool uses the known reference PDF's venue or the selected slice. Family mixing carries no penalty. Shading and offset translucent boxes are advisory. Crop errors, outlines and raster labels can limit these measurements. The separate source-art style reference contains 312 selected figures.

## Sections, wording and printed labels

Main section shares use body words including inline citations. Named sections are grouped by heading, with nested Related Work counted separately. Unmatched text stays in the denominator. Each section uses only references with that section. Acknowledgments and funding statements are excluded from body words. Balance measures each share’s distance from its median, divided by the distance from the median to P15 below or P85 above. It uses the largest such deviation among the introduction, related work, method and experiments. Its P85 and P95 cutoffs come from reference papers scored with their own shares removed. The conclusion is assessed separately on body share alone. Its word and paragraph counts are descriptive. Paragraphs, marked footnotes below short separator rules and PDF citation labels are estimates. When available, Related Work uses distinct TeX citation keys.

The fixed 2020–2022 comparison tracks six literal terms in prose excluding headings and captions. Missing result(s) or at least four absent terms triggers a hint. Three missing terms would flag 19/102 early papers, four flag 2/102. Table caption performance is descriptive. Only cleanly met the domain-neutral, zero-early-frequency and recurring-draft criteria in the screened framing list. Abstract percentages, “We evaluate” and combined conclusion headings use the full 149-paper comparison. These observations describe the selected sample and cannot establish authorship.

For two-column PDFs with at least two main figures, the width estimate uses the ink above each caption relative to the text block. Table focus checks percentages, time, currency, length or scale, counts and scores, plus changes in header bands. Crop errors and text in data cells can affect both checks. Label comparisons include appendix material and show only concrete matches between a header and its caption or between labels with the same point budget.

The report shows up to four main tables, flagged tables first. Each entry shows its page minus the page of its first mention in body prose, a short excerpt, width, height, area, ink and number count. Dimensions are relative to the estimated text block. Ink includes shading and counts grayscale pixels below 185 at 144 dpi. Percentiles use main tables from the 149 ML/NLP papers, excluding all tables from the input PDF if present. The hint covers a gap of at least two pages in either direction, height and area both above P95, or ink above P95 with area above P75. A missing mention or a one-page lead alone does not trigger it. Check the PDF when captions, borders or scanned text are difficult to extract.

## Local language checks

Every run includes spaCy, including runs narrowed with `--only`. The installer fetches the pinned `en_core_web_sm` 3.8.0 wheel from the official spaCy model release. An offline install needs the dependencies and model wheel in the installer cache. If the model is missing, the command exits 2 with instructions to restore it using `python -m spacy download en_core_web_sm`.

The parser checks all 8–60 word sentences in main-body paragraphs of at least 12 words. It measures the share of transitive verbs among verbs with non-person noun subjects, the share of passive verbs among lexical verbs, and the mean fraction of distinct lemmas in sliding windows of 50 verbs. Shorter samples use one window. Subjects, objects and voice are estimates from dependency parses. Section shares include their denominators. Subject and verb counts use the subject token and verb lemma. Section MATTR-50 comparisons require a full window. Measurements outside the selected slice’s P5–P95 band are advisory.

The caption check quotes noun stacks with at least four components, counting hyphenated modifiers separately. JSON also lists noun phrases with a shared head across sections.

## Printed visuals

The figure pillar also checks main-body geometry directly in the compiled PDF. It compares the draft with measurable papers of the same column layout from 2020–22, independently of the writing slice except for the Systems option below. The pool has 48 two-column and 54 one-column papers before excluding a matching PDF. The report shows the actual sample size for each rule. Missing evidence appears as Visual N/A in coverage and null in raw metrics, outside the scored list.

These are review prompts. They never block strict mode. Most compare against one tail of the distribution. Same-level heading gaps use both tails. All-open frames and missing notes after page one report occurrence rates. The latter applies only to two-column papers. Page-one note blocks are counted separately because they can contain author information.

In 1.8.1, `FG.tall_subplot` compares the smallest axes width divided by height with P10 for the same column layout. The early ML/NLP samples contain 25 two-column papers and 27 one-column papers with detected frames. With `--domain systems`, this check uses 16 early two-column Systems papers and has no one-column reference. Locations give each flagged frame’s top-left corner and size in PDF points. Frame numbers follow detection order and may differ from lettered panel labels.

Panel comparisons use independently detected axes frames, including insets. Tick size, panel lettering and arrowheads require native PDF evidence. Mixed image and vector figures retain their native geometry. Solid-color comparisons use repeated printed pixels and may exclude photographs. Table heading overhang requires aligned body rows. A full-width table on a one-column page is inapplicable.

## Compound nouns, captions and PDF proofs

Version 1.8 adds 13 advisory comparisons. In the writing pillar, `distinct_hyp2` locates a pair of adjacent sentences in one section and lists distinct hyphenated modifiers before common nouns. Each sentence needs a finite verb and 8–60 alphabetic words. A spelling must appear intact in a visible PDF span on the paragraph’s pages. This conservative test can miss modifiers split across spans. The body compound count uses adjacent common nouns linked by a compound dependency per 100 alphabetic words. Pairs missing from the early ML/NLP vocabulary help select examples only. Both density checks use 102 early ML/NLP papers or 17 early Systems papers with `--domain systems` (an alias for `--slice systems`), before excluding the input.

The figure pillar compares table band fill, printed caption lengths and heights, neighboring plot clearance, solid color lightness levels, inline emphasis, header rule spacing, adjacent figures and tables, and full-width floats on pages 2–7. Band fill includes neighboring content at the same height. The caption comparison requires a complete observed sequence of figure numbers. The plot comparison needs a unique vertical title, a numeric scale and a left neighbor. Only eight early two-column papers supply this comparison. Review numbers require a repeated margin sequence and a verified ink overlap. Wrapped links require a shared destination on successive lines in the same column. Both PDF checks use direct evidence without a percentile threshold.

## Rebuilding and testing

```bash
python tests/test_paper_lint.py
python scripts/build_ref_stats.py --compare Draft=manuscript.pdf
python scripts/build_ref_stats.py --rebuild
nice -n 10 python scripts/build_semantic_stats.py --rebuild
python scripts/build_patterns.py
python scripts/build_visual_stats.py
python scripts/build_extensions.py density
python scripts/build_extensions.py printed
uv build --wheel --offline
```

All four rebuilds need the local PDFs listed in the manifest. The writing rebuild validates all entries before exchanging the staged data directory on Linux or macOS. Running `scripts/build_semantic_stats.py` without `--rebuild` regenerates the distributions from the frozen semantic CSV files. The comparison command is read-only.

## License & Acknowledgements

Code is released under the [MIT License](LICENSE).

Deterministic formatting, citation, layout, and figure-hygiene rules in `zlab_lint` are adapted from [`zlab-princeton-internal`](https://github.com/zlab-princeton-internal/writing-guide) (`writing-guide`, `figure-guide`, `ai-paper-checking`), licensed under CC-BY-4.0.
