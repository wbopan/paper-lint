# paper-lint 1.3.0

> Use these diagnostics to improve readability and presentation. Avoid edits made only to change a number, and tell the user when a warning does not fit the paper.

Run locally on a compiled PDF or a paper directory. A directory with the root LaTeX file, bibliography and figure sources enables source locations, citation checks and individual graphic audits. A PDF alone supports text, layout and printed figure checks. The default installation needs no model weights, API keys or network access at runtime.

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

## Reading a report

The summary counts **High Priority** and **Mid Priority** findings, then **Good** checks. The three counts add up to the length of the flat list. High covers confirmed errors, core language and clarity features, key visual readability checks and two non-person subject checks. Mid covers the remaining features. Every result includes the feature name and ID, priority, measurement and location, criterion, status, explanation and suggestion. All reported checks are visible by default. Counts depend on the available measurements and source files. Rules that only emit locations for individual defects add a row when they find one. The compatibility flag `--all` shows the same list.

The 38 writing features each show the strongest applicable measurement. Each feature has its own status.

| Status | Two-sided measurement | Upper-only measurement |
|---|---|---|
| Good | P10 through P90 | At most P90 |
| Can Be Improved | P5 through below P10, or above P90 through P95 | Above P90 through P95 |
| Needs Revision | Below P5 or above P95 | Above P95 |

Numeric bursts, concept overload, marked contrasts and other upper-only signals never penalize low values. Comparisons use the observed value against the reference quantiles. Ties can make the displayed percentile differ from a cutoff. Local checks state their own criteria.

A completed run exits 0 by default. `--strict` exits 1 only for confirmed errors such as unresolved references, missing citation keys, repeated prose, compiler errors in a current log or a main-text page beyond an explicit `--page-limit`. Statistical outliers, rasterized figures and estimated page spillover are advisory. Missing inputs, stale PDFs, invalid baselines and parse failures exit 2.

JSON includes `summary.high`, `summary.mid`, `summary.good`, `checks`, `errors`, `guidance`, `raw_metrics`, the PDF hash and the underlying measurements in `text_stats.comparisons`. Only a check with `blocks_gate` set to true triggers strict exit 1. Use `--compare-prev` to compare counts and raw measurements across drafts.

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

Names come from headings, emphasized terms, table rows and selectable diagram text. The two-word share is compared with all 149 papers. Rare names are ranked by mean word surprisal in these naming slots with a reference paper's own counts removed. Rarity alone is descriptive. A separate check quotes two- and three-word function phrases or transitions repeated at least four times on one page. It filters out phrases that meet this condition in at least 5% of the 149 reference papers and shows the rarest remaining phrases first, with up to two sentence examples.

Printed figures include minimum text, character-weighted median type size relative to body text, percentiles and font counts. Set `--venue` to compare with one conference. Otherwise the tool uses the known reference PDF's venue or the selected slice. Family mixing carries no penalty. Shading and offset translucent boxes are advisory. Crop errors, outlines and raster labels can limit these measurements. The separate source-art style reference contains 312 selected figures.

## Optional local semantic diagnostics

Install the extra and cache the pinned models once on a connected machine. The CLI always loads these models locally.

```bash
pip install 'paper-lint[semantic]'
python -m spacy download en_core_web_sm
hf download allenai/scibert_scivocab_uncased config.json vocab.txt --revision 24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1
hf download allenai/scibert_scivocab_uncased model.safetensors --revision 7455e7e122a25ed9e2ddb583f08e2de175bfcae7
paper-lint manuscript.pdf --semantic --strict
```

The local pass measures five verb statistics against the selected slice and identifies caption noun stacks with at least four components, counting hyphenated modifiers separately. It evaluates all eligible main-body sentences of 8–60 words in paragraphs of at least 12 words. Above 400 sentences, the 400 lowest content SHA256 hashes are used for masked inference. SciBERT masks each eligible single-token verb once and reports surprisal in nats. spaCy dependencies approximate subjects and objects. Verb results outside P5–P95 are advisory. Missing optional packages or model files produce a visible coverage note. Similarity pairs and shared noun heads are retrieval aids in JSON.

## Rebuilding and testing

```bash
python tests/test_paper_lint.py
python tests/test_paper_lint.py --semantic
python scripts/build_ref_stats.py --compare Draft=manuscript.pdf
python scripts/build_ref_stats.py --rebuild
nice -n 10 python scripts/build_semantic_stats.py --rebuild
uv build --wheel --offline
```

Use the semantic environment for both commands involving semantic models. Both rebuilds need the local PDFs listed in the manifest. The writing rebuild validates all entries before exchanging the staged data directory on Linux or macOS. Running `scripts/build_semantic_stats.py` without `--rebuild` regenerates the distributions from the frozen semantic CSV files. The comparison command is read-only.

## License & Acknowledgements

Code is released under the [MIT License](LICENSE).

Deterministic formatting, citation, layout, and figure-hygiene rules in `zlab_lint` are adapted from [`zlab-princeton-internal`](https://github.com/zlab-princeton-internal/writing-guide) (`writing-guide`, `figure-guide`, `ai-paper-checking`), licensed under CC-BY-4.0.
