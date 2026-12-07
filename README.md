# prior-art-triage

**Can combining patent search systems find more of the prior art a patent examiner actually cites?**

A patent examiner deciding whether an invention is new has to find earlier documents ("prior art") that
disclose it. This project measures search systems against the references real US examiners cited, and
tests one idea with a pre-registered experiment: different retrieval models find *different* cited
references, so fusing their rankings should put more of them on the first page.

**Result (test split, 4,837 queries, scored once after pre-registration):** fusing four released systems
raises recall@10 from 0.562 to 0.569 over the benchmark's best released system
(+0.7 points, paired bootstrap 95% interval +0.1 to +1.3). The gain is real but small, while the ceiling
is large: on dev, the union of all 14 systems' top-10 lists holds 0.73 of cited references against 0.55 for
the best single system. Simple fusion recovers only a small part of that gap.

## Data

[Patent Mechanics Prior-Art Bench v1](https://huggingface.co/datasets/patentmechanics/prior-art-bench-v1)
(CC-BY-4.0). Each query is the claim set of a US application or a patent challenged at the PTAB
(Patent Trial and Appeal Board). The relevant documents are the patent families the examiner or board cited
against it: grade 3 for an "X" citation (anticipates or makes obvious on its own) and grade 2 for "Y"
(relevant in combination). Only references published before the query's priority date count.
The dataset also releases ranked runs from 14 retrieval systems, which this project uses as inputs.

| split | scored queries | use here |
|---|---|---|
| dev | 4,561 | all design choices; split into halves A and B by a hash of the query id |
| test | 4,837 | scored once, after `PREREGISTRATION.md` was committed |

## What is in this repository

| file | what it does |
|---|---|
| `src/scoring.py` | Family-level scorer: recall@10/100/1000, nDCG@10 (gain = grade), MRR@10, hit@k, documents read before the first cited reference; paired bootstrap. Reproduces the benchmark's published test numbers to 4 decimals (BM25 R@10 0.3262; best released system 0.5622). |
| `src/sample_pipeline.py` | A search engine built from scratch on the dataset's 1,000-query / 10,000-document sample: BM25, dense retrieval (bge-small), and their fusion, with the benchmark's date and own-family filters. |
| `src/fusion.py` | Weighted reciprocal-rank fusion (RRF). |
| `src/select_fusion.py` | Chooses which systems to fuse and their weights (greedy forward selection on dev half A), the RRF constant k (sweep on dev half A), and checks the choice on dev half B. |
| `PREREGISTRATION.md` | The hypothesis, systems, metrics and analysis, committed before any test scoring. |
| `src/score_test.py` | The single test-split run. |
| `src/analysis.py` | Dev-split analysis and the figures below. |
| `results/` | JSON outputs of every step. |

## 1. A search engine from scratch (sample config)

On the 1,000-query sample (771 queries with scorable citations, 10,000 candidate documents), searching with
the full claim set versus claim 1 only:

| system | query | R@10 | R@100 | nDCG@10 | hit@10 |
|---|---|---|---|---|---|
| BM25 | all claims | 0.627 | 0.857 | 0.527 | 0.773 |
| dense (bge-small-en-v1.5) | all claims | 0.560 | 0.804 | 0.464 | 0.729 |
| **BM25 + dense (RRF)** | all claims | **0.669** | **0.905** | **0.553** | **0.820** |
| BM25 | claim 1 | 0.557 | 0.814 | 0.450 | 0.707 |
| dense | claim 1 | 0.484 | 0.766 | 0.384 | 0.655 |
| BM25 + dense (RRF) | claim 1 | 0.606 | 0.864 | 0.493 | 0.763 |

Two lessons that carry over: a general-purpose embedding model is weaker than BM25 on patent text, yet
fusing them beats both; and the dependent claims carry useful search terms (claim 1 alone loses 5–7 points).
These numbers are on a 10k-document pool and are not comparable to the full-corpus numbers below.

## 2. Different systems find different references (dev)

![recall@10 of each released system on dev](figures/systems_r10.png)

If an examiner could read the top 10 of all 14 systems, they would see 73% of the cited references on an
average query; the best single system shows 55%. The fusion chosen on dev (weights in
`results/fusion_config.json`) is the best system (weight 1.0) plus `qwen3-embedding-0.6b-finetuned-soup`,
`patembed-large` and `anticipate-0.6b` (0.5 each), k = 30. Its dev figure of 0.567 includes half A, which
was used for tuning; on the held-out half B it gained +0.9 points (95% interval +0.05 to +1.8).

## 3. Pre-registered test result

| | R@10 | nDCG@10 | R@100 | R@1000 | hit@10 | median docs to first cited ref |
|---|---|---|---|---|---|---|
| BM25 (context) | 0.326 | 0.249 | 0.584 | 0.820 | 0.491 | 11 |
| A: best released system | 0.562 | 0.436 | 0.821 | 0.939 | 0.749 | 3 |
| **B: fusion (this repo)** | **0.569** | **0.445** | **0.828** | **0.942** | **0.753** | 3 |
| benchmark full system (context) | 0.618 | 0.495 | 0.821 | 0.939 | 0.794 | 2 |

Paired differences B − A (2,000 bootstrap resamples over queries):

| metric | difference | 95% interval |
|---|---|---|
| recall@10 (primary) | +0.0068 | +0.0008 to +0.0130 |
| nDCG@10 | +0.0083 | +0.0038 to +0.0129 |
| recall@100 | +0.0074 | +0.0035 to +0.0111 |
| recall@10, office-action queries (n = 2,368) | +0.0099 | +0.0014 to +0.0182 |
| recall@10, PTAB queries (n = 2,469) | +0.0039 | −0.0047 to +0.0125 |

The hypothesis holds on the primary metric, but the effect is under one point, and for PTAB queries it is
not distinguishable from zero. The benchmark's full system, which re-ranks system A's list with a model
that is not released, gains 5.6 points; it is shown for context, not as a fair comparison.

## 4. What this means for an examiner (dev)

![share of queries with a cited reference found within n documents](figures/examiner_workload.png)

With the best systems, an examiner finds a cited reference in the first 3 documents for 58% of queries and
in the first 10 for 75–76%; with BM25, which is close to classic keyword search, those figures are 35% and
51%. Citations that are relevant only in combination (Y) are harder than stand-alone ones (X): recall@10
0.48 vs 0.58 for the fusion, the same gap as for every other system (`results/dev_analysis.json`).

## Limitations

- Labels are what examiners cited, not everything relevant. A system can be penalised for finding
  prior art the examiner missed.
- The fusion uses released run files, so it only re-orders what other systems found; it cannot find a
  reference none of them retrieved in their top 200.
- US-only queries; the corpus and labels come from one office's practice.
- The sample-config search engine runs on a 10k-document pool, not the full corpus (8 GB laptop).

## Next step

The ceiling analysis says the references are already in the candidate lists; the order is the problem.
That points to a re-ranker that reads the claim and each candidate (the benchmark's own re-ranker gains
5.6 points), for example an LLM judging whether a candidate discloses each claim element, evaluated with
the same scorer and the same pre-registration discipline.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("patentmechanics/prior-art-bench-v1", repo_type="dataset", local_dir="data",
                  allow_patterns=["queries/*", "qrels/*", "sample/*", "runs/*.dev.parquet", "runs/*.test.parquet", "README.md"])
EOF
python src/sample_pipeline.py     # ~8 min on an M1 laptop
python src/select_fusion.py
python src/score_test.py
python src/analysis.py
```

Data: Patent Mechanics Prior-Art Bench v1, CC-BY-4.0. Code: MIT.
