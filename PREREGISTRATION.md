# Pre-registration: test-split comparison

Written and committed **before** any of this project's systems were scored on the test split. The git
commit that adds this file is the timestamp. The only test-split scoring done earlier was re-scoring three
of the benchmark's published run files to check that `src/scoring.py` reproduces the published numbers
(BM25, Anticipate-0.6B, and Anticipate-0.6B + passages + CPC strict + BM25: all matched to 4 decimals).

## Hypothesis
Different retrieval models find different examiner-cited references (on dev, the union of all 14 released
systems' top-10 lists holds 69% of cited families, the best single system 51%). Weighted reciprocal-rank
fusion of a few complementary systems should therefore raise recall@10 over the benchmark's best released
system.

## Systems compared
- **A:** `anticipate-0.6b-passages-cpc-bm25`, the benchmark's best released run.
- **B:** weighted RRF of released runs, fixed in `results/fusion_config.json`:
  - `anticipate-0.6b-passages-cpc-bm25` (weight 1.0)
  - `qwen3-embedding-0.6b-finetuned-soup` (0.5)
  - `patembed-large` (0.5)
  - `anticipate-0.6b` (0.5)
  - k = 30, each system's top 200 families, the rest of the list filled from system A's ranking.

All of these choices were made on the dev split only: systems and weights by greedy forward selection on
dev half A, k by a sweep on dev half A, checked on dev half B (R@10 +0.9 points, 95% interval +0.05 to +1.8).

## Metrics and analysis
- **Primary:** recall@10 on the 4,837 scored test queries; paired bootstrap 95% interval of B − A
  (2,000 resamples over queries, seed 0).
- **Secondary:** nDCG@10, recall@100, recall@1000, hit@10, median documents read before the first cited
  reference; recall@10 by query source (office actions, PTAB).
- **Context only:** BM25 and the benchmark's full system (it uses a re-ranker that is not released, so it
  is not a fair comparison for a fusion of released runs).
- The test split is scored once with `src/score_test.py`. Whatever the result, it is reported as is.
