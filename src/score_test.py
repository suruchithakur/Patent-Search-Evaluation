"""Score the pre-registered comparison on the test split. Run once, after PREREGISTRATION.md is committed.

Reads results/fusion_config.json (chosen on dev only) and compares, on the 4,837 scored test queries:
  A = the benchmark's best released system (fusion_config["start_system"])
  B = this project's fusion of released runs
Primary: recall@10, paired bootstrap 95% interval of B - A (2,000 resamples, seed 0).
Secondary: nDCG@10, recall@100, recall@1000, hit@10, docs-to-first-hit; all of these by query source.
Context only (not part of the comparison): BM25 and the benchmark's full system, which uses a
re-ranker that is not released.
Writes results/test_results.json.
"""
import json

from fusion import rrf
from scoring import DATA, METRICS, load_gold, load_queries, paired_bootstrap, per_query, read_run, summary

OUT = DATA.parent / "results"
EXTRA = METRICS + ("hit@10", "docs_to_first_hit")


def main():
    cfg = json.loads((OUT / "fusion_config.json").read_text())
    queries, gold = load_queries(), load_gold()
    runs = {s: read_run(DATA / f"runs/{s}.test.parquet") for s in cfg["weights"]}
    fused = rrf(runs, cfg["weights"], k=cfg["k"], depth=cfg["depth"], backfill=cfg["backfill"])

    a = per_query(runs[cfg["start_system"]], gold, queries, "test")
    b = per_query(fused, gold, queries, "test")
    context = {name: per_query(read_run(DATA / f"runs/{name}.test.parquet"), gold, queries, "test")
               for name in ("bm25", "full-system")}

    report = {
        "config": cfg,
        "A_start_system": summary(a, EXTRA),
        "B_fusion": summary(b, EXTRA),
        "paired_B_minus_A": {m: paired_bootstrap(a, b, m) for m in ("recall@10", "ndcg@10", "recall@100")},
        "paired_B_minus_A_by_source": {
            src: paired_bootstrap(a[a.source == src], b[b.source == src], "recall@10") for src in ("us_oa", "ptab")},
        "median_docs_to_first_hit": {"A": float(a.docs_to_first_hit.median()), "B": float(b.docs_to_first_hit.median()),
                                     **{k: float(v.docs_to_first_hit.median()) for k, v in context.items()}},
        "context": {k: summary(v, EXTRA) for k, v in context.items()},
    }
    (OUT / "test_results.json").write_text(json.dumps(report, indent=2))
    for k in ("A_start_system", "B_fusion"):
        print(k, report[k]["all"])
    print("paired:", report["paired_B_minus_A"])
    print("by source:", report["paired_B_minus_A_by_source"])
    for k, v in report["context"].items():
        print("context", k, v["all"])


if __name__ == "__main__":
    main()
