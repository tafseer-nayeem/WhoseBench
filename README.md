<h1 align="center">WhoseBench</h1>
<p align="center"><strong><a href="https://arxiv.org/abs/2610.19268">Whose Data, Whose Benchmark? A User-Centric Framework for Auditing Evaluation Resources</a></strong></p>
<p align="center">
  <a href="https://arxiv.org/abs/2610.19268"><img src="https://img.shields.io/badge/arXiv-2610.19268-B31B1B" alt="Paper on arXiv"></a>
  <a href="https://tafseer-nayeem.github.io/WhoseBench/"><img src="https://img.shields.io/badge/Project-Website-19476B" alt="Project website"></a>
  <a href="https://tafseer-nayeem.github.io/WhoseBench/#checklist"><img src="https://img.shields.io/badge/Audit-Checklist-08736B" alt="Interactive audit checklist"></a>
</p>
<p align="center">
  <a href="#findings">Findings</a> · <a href="#audit-a-benchmark">Audit a benchmark</a> · <a href="#repository-map">Repository map</a> · <a href="#quick-start">Quick start</a> · <a href="#citation">Citation</a>
</p>

## How well do benchmarks represent the people they are meant to serve?

Where does a benchmark score apply? A dataset can document every source and still leave a school or clinic unsure whether its users’ language and circumstances are represented. Our audit connects the examples, human judgments and scoring rules behind each result to the claims it can support.

WhoseBench distinguishes **source users**, who contribute content and judgments, from **target users**, the people whose needs a benchmark score is meant to represent. We examine that relationship across **11 text benchmarks and five image-text resources** using [seven audit dimensions](https://tafseer-nayeem.github.io/WhoseBench/#framework).

We examine whose language earns credit, which countries appear in captions and how closely that visibility tracks economic output. Consider how two users might answer the same question.

### When does an equivalent answer lose credit?

Write **Jaguars' defense** in one DROP question and the scorer awards full credit. Write **Jaguars' defence** and exact match drops to zero. The answer means the same thing. A spelling convention changes the score.

| Original answer | Alternative | Exact match | Token F1 |
| :--- | :--- | ---: | ---: |
| Jaguars' defense | Jaguars' defence | 100% → 0% | 100% → 50% |
| April 23, 1734 | 23 April 1734 | 100% → 100% | 100% → 100% |
| April 23, February 3 | 23 April, 3 February | 100% → 0% | 100% → 100% |

[Examples from the DROP scoring records](results/evaluation_sensitivity_broad/official_drop_paired_records.csv). The last example earns full token credit because it preserves the words and numbers, even though their order changes.

## Findings

| Research question | What we found | Explore |
| :--- | :--- | :--- |
| Which conventions appear most often? | US forms account for 62.4% to 94.4% of detected signals. Even after excluding spelling, they remain the majority in eight of 11 benchmarks. | [Conventions](results/convention/) |
| Do equivalent answers earn equal credit? | Across 12 eligible DROP variants from 11 questions, exact match fell from 100% to 33.3%. Token F1 retained more credit at 77.2%. | [Scoring](results/evaluation_sensitivity_broad/) |
| Which places appear in captions? | The US leads in four resources and Iceland leads in CC12M. Across all five, country visibility tracks economic output more closely than population. | [Geography and GDP](results/geographical_profiling/) |
| Can readers verify whom a benchmark serves? | All 16 resources document where the content comes from. All mention intended uses, but none provide enough evidence to verify the fit for target users. | [Documentation](data/documentation_audit/) |

### What explains the differences between countries?

Across five resources, GDP alone explained more variation in country mentions (mean R² = 0.614) than tourism (0.347) or population (0.252). Adding population to GDP raised the mean to just 0.617. The outcome is the country named in the text, which may differ from where a photograph was taken (Table 13).

**Checking the documentation rubric.** Two annotators agreed on 95 of 96 decisions before adjudication (Cohen’s κ = 0.984). The one disagreement was whether CC12M’s image URLs gave readers enough information to determine the source or geographic context (Table 15).

## Audit a benchmark

1. **Identify the people involved.** Use the [audit questions](data/audit_taxonomy.csv) to compare who supplies the content, who decides what counts as correct, and who will rely on the score.
2. **Test a scoring decision.** Take an accepted answer and change one convention while preserving meaning. Record both scores and the accepted references. [See worked examples](results/evaluation_sensitivity_broad/).
3. **Document the evidence.** Review the [six-question checklist](https://tafseer-nayeem.github.io/WhoseBench/#checklist), score each criterion with the [rubric](data/documentation_audit/documentation_audit_rubric.csv), and use the [reporting template](data/documentation_audit/documentation_template.csv) to record gaps and recommended uses.

## Repository map

| Path | Contents |
| --- | --- |
| [`data/audit_taxonomy.csv`](data/audit_taxonomy.csv) | Seven dimensions, questions, and operational signals. |
| [`data/benchmark_sources/`](data/benchmark_sources/) | Resource selection, source references, and acquisition coverage. |
| [`data/convention_detector_inventory/`](data/convention_detector_inventory/) | Convention inventories and tests. |
| [`data/country_resolver_lexicons/`](data/country_resolver_lexicons/) | Released country lexicon used by the geographic audit. |
| [`data/documentation_audit/`](data/documentation_audit/README.md) | Rubric, evidence anchors, two annotator sheets, adjudication, agreement, and reusable template. |
| [`results/convention/`](results/convention/README.md) | Text-audit tables and PDF figures. |
| [`results/geographical_profiling/`](results/geographical_profiling/README.md) | Country visibility and GDP-association tables and figures. |
| [`results/evaluation_sensitivity_broad/`](results/evaluation_sensitivity_broad/README.md) | Item-level answer pairs and benchmark-specific scorer summaries. |
| [`scripts/`](scripts/README.md) | Acquisition, detection, aggregation, agreement, scoring, and validation code. |
| [`DATA_SOURCES.md`](DATA_SOURCES.md) | Provenance, licensing, and rerun boundaries. |

## Quick start

Python 3.10 or newer is required. The included-output validator uses only the standard library, so it can run before installing optional analysis dependencies:

```bash
python3 scripts/validate_outputs.py
```

For the analysis scripts:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Recompute documentation agreement from the released annotation sheets:

```bash
.venv/bin/python scripts/documentation_audit/compute_documentation_audit_agreement.py \
  --input-dir data/documentation_audit --output-dir /tmp/whosebench_agreement
```

Recompute the paired scoring analysis (downloads pinned upstream reference data):

```bash
.venv/bin/python scripts/sensitivity/run_paired_official_scoring.py \
  --output-dir /tmp/whosebench_paired_scoring
.venv/bin/python scripts/sensitivity/run_truthfulqa_generation_similarity.py \
  --records /tmp/whosebench_paired_scoring/truthfulqa_reference_diagnostic_records.csv \
  --output-dir /tmp/whosebench_truthfulqa_similarity
```

The DROP analysis uses the bundled AllenNLP evaluator. See [attribution and license](scripts/sensitivity/third_party/). The TruthfulQA analysis compares valid reference variants using similarity metrics. Both analyses isolate scorer behavior without generating new model answers.

## Data and licensing

This repository includes the audit code, annotations, lexicons, derived tables and figures. The [source guide](DATA_SOURCES.md) explains how to obtain the original benchmark corpora and images for full reruns. The validator checks selected released values.

Use the included country lexicon for reproduction. Newer Babel or GeoNames releases may change the entries. The optional builder requires `--output-csv` and leaves the included lexicon intact by default. See the [repository license](LICENSE) and [source-specific terms](DATA_SOURCES.md).

## Citation

```bibtex
@misc{nayeem2026whosebench,
  title = {Whose Data, Whose Benchmark? A User-Centric Framework for Auditing Evaluation Resources},
  author = {Nayeem, Mir Tafseer and Rafiei, Davood},
  year = {2026},
  archivePrefix = {arXiv},
  eprint = {2610.19268},
  url = {https://arxiv.org/abs/2610.19268}
}
```
