# paper-lint 1.3.0

> Use these diagnostics to improve clarity, visual quality and the natural flow of a 2020–2023 top-conference paper. Never pad text, delete words mechanically or split sentences to change variance just to pass. If a warning does not fit the paper, tell the user which one and why, and leave the passage intact.

Run locally on a compiled PDF or a paper directory. A directory with the root LaTeX file, bibliography and figure sources enables source locations, citation checks and individual graphic audits. A PDF alone supports text, layout and printed figure checks. The default installation needs no model weights, API keys or network access at runtime.

```bash
uv venv
uv pip install -e .
source .venv/bin/activate
paper-lint manuscript.pdf --out review.md --json review.json
paper-lint manuscript/ --strict --slice ml
paper-lint manuscript/ --slice nlp --venue ACL --all
paper-lint manuscript/ --polish --compare-prev review.json --json next.json
```

Use `--tex` and `--bib` to select files explicitly. Use `--only writing,zlab`, `--only figure` or `--no-figlint` for narrower runs. Coverage is included in the report. Only `--llm` sends manuscript passages to a configured chat completions endpoint. Review the destination and permissions before enabling it.

## Reading a report

The summary gives the verdict, issue counts, reference size, PDF SHA256 and any change from a previous report. One list follows, ordered by urgency. Each item gives the observed value and comparison, why it matters and where to look. The 38 core writing checks show the strongest signal among related measurements. Local findings vary by manuscript. Markdown hides Good checks unless you request `--all`. JSON always includes `guidance`, `verdict.status`, the full `checks` list, `raw_metrics` and supporting evidence. Each check has an `id`, `title`, `status`, `blocks_gate`, `value_and_range`, `why` and `where`. Use the raw metric keys to compare revisions because the most unusual measure can change.

| Verdict | Meaning | Default exit | `--strict` | `--polish` |
|---|---|---:|---:|---:|
| Needs Revision | A hard defect or the joint writing limit requires attention | 0 | 1 | 1 |
| Can Be Improved | At least one advisory remains | 0 | 0 | 1 |
| Good | Every evaluated check is clear | 0 | 0 | 0 |
| Incomplete | Parsing failed, the body was empty or required data was unavailable or invalid | 2 | 2 | 2 |

Hard defects include broken references, duplicated prose and rasterized main charts. Appendix graphics are informational. `--polish` requires zero EXTREME measurements and no remaining advisories. Its P15–P85 targets cover paragraph length variation, function word patterns, prepositions, infinitives, local coherence, sentence overlap, word model entropy, compression and lexical diversity. For acronym and concept load, modifier stacks, numeric bursts, inline scores, repetitive constructions, rare word pairs, vocabulary surprisal and sentence-level surprisal variation, only the upper limit applies (P85). A low count never requires adding clutter. Where zero is common, the target also uses only the upper limit.

Determiner-free sentences, semicolons, equation density, section shares and figure subpanel counts remain descriptive. The long-paragraph warning starts at 25 lines in a two-column paper or 13 lines in a single-column paper. The advisory status stays visible when it blocks polishing.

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

The last two slices are optional comparisons. All slices use the same 149-paper vocabulary, language model, naming reference, layout thresholds and writing gate. Systems papers are scored as external texts against that model.

Writing measurements outside P10–P90 merit review. Values beyond P5 or P95 contribute to the joint test. For metrics where zero is common, the upper thresholds are P75 and P90. Extreme tails begin at P2 and P98 within those outliers. The test groups related signals internally and allows up to two groups with multiple outliers. It also allows at most nine extreme measurements across all fidelity metrics. The same limits apply to each slice. In leave-one-out calibration, 117/149 papers cleared both limits (78.52%). The extreme count had median 5, P75 7, P90 11, P95 11.6 and maximum 24. This measures agreement with the calibration sample. It cannot establish quality or authorship.

Names come from headings, emphasized terms, table rows and selectable diagram text. The two-word share is compared with all 149 papers. Rare names are ranked by mean word surprisal in these naming slots with a reference paper's own counts removed. Rarity alone is descriptive and available through `--all`. A separate check quotes two- and three-word function phrases or transitions repeated at least four times on one page.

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
