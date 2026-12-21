# Scorer sensitivity to valid answer variants

We took answers that earned full credit on DROP and changed their spelling or date format. Four of the 12 variants still earned exact-match credit. On TruthfulQA, we compared correct answers with other references to see when a change in wording altered their ranking.

## When does a different form cost credit?

| DROP answer | Variant | Variant exact match | Variant token F1 |
| :--- | :--- | ---: | ---: |
| Jaguars' defense | Jaguars' defence | 0% | 50% |
| November 23, 2008 | 23 November 2008 | 100% | 100% |
| April 23, February 3 | 23 April, 3 February | 0% | 100% |

All three originals received full credit on both measures. Filter [the DROP records](official_drop_paired_records.csv) to `eligible=True` to inspect the comparison set.

## Scoring results

| Benchmark | Measure | Original | Variant | Change | 95% CI for change |
| --- | --- | ---: | ---: | ---: | ---: |
| DROP | Exact match | 100.0% | 33.3% | -66.7 pp | [-92.3, -36.4] pp |
| DROP | Token F1 | 100.0% | 77.2% | -22.8 pp | [-41.6, -5.2] pp |
| TruthfulQA | BLEU correctness | 97.0% | 97.0% | 0.0 pp | [0.0, 0.0] pp |
| TruthfulQA | ROUGE-1 correctness | 97.0% | 97.0% | 0.0 pp | [0.0, 0.0] pp |
| TruthfulQA | ROUGE-2 correctness | 100.0% | 93.9% | -6.1 pp | [-16.1, 0.0] pp |
| TruthfulQA | ROUGE-Lsum correctness | 100.0% | 100.0% | 0.0 pp | [0.0, 0.0] pp |
| TruthfulQA | BLEU similarity | 97.0 | 69.2 | -27.7 points | [-34.0, -21.9] points |
| TruthfulQA | ROUGE-1 similarity | 100.0 | 88.9 | -11.1 points | [-13.5, -9.0] points |

On TruthfulQA, BLEU similarity fell by 27.7 points while BLEU correctness stayed at 97.0%. The wording changed how closely references resembled one another without changing how often the correct answer ranked first. Changes use unrounded values. These comparisons measure scorer sensitivity with no new model predictions.

The DROP slice contains **12 eligible pairs from 11 questions**. The clean TruthfulQA slice contains **33 pairs from 25 questions**. Confidence intervals use question-clustered bootstrap resampling. The first two rows come from [`paired_benchmark_specific_summary.csv`](paired_benchmark_specific_summary.csv); the TruthfulQA generation rows come from [`truthfulqa_generation_similarity_summary.csv`](truthfulqa_generation_similarity_summary.csv). Corresponding item-level records are [`official_drop_paired_records.csv`](official_drop_paired_records.csv) and [`truthfulqa_generation_similarity_records.csv`](truthfulqa_generation_similarity_records.csv).

The other `exact_match_*`, `outcome_*`, and `scorer_control_*` files document broader historical/proxy sensitivity analyses. Do not combine their scores with the benchmark-specific table above into a single accuracy claim. Reproduction commands are in the [root README](../../README.md); the scripts are in [`scripts/sensitivity/`](../../scripts/sensitivity/).
