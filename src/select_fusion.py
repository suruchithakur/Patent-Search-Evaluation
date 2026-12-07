"""Choose a fusion of released runs using the dev split only.

Procedure (fixed before running):
  1. Split dev queries into halves A and B with a salted hash (fusion.half).
  2. Start from the strongest single run on dev-A.
  3. Greedy forward selection on dev-A: at each step try adding every remaining system with
     weight 0.5, 1 or 2; keep the addition that raises dev-A recall@10 the most. Stop when no
     addition improves it by at least 0.002, or after 6 systems.
  4. Tune the RRF constant k over {10, 30, 60, 100} on dev-A for the selected weights.
  5. Append the start system's remaining ranking after the fused families (backfill), so lists
     stay 1,000 long; this does not change the top 200.
  6. Report the selected fusion on dev-B (never used for selection), with a paired bootstrap
     against the starting system. The test split is not read here.
Writes results/fusion_config.json and results/fusion_selection.json.
"""
import glob
import json
import os

from fusion import half, rrf
from scoring import DATA, load_gold, load_queries, paired_bootstrap, per_query, read_run, summary

OUT = DATA.parent / "results"
DEPTH = 200


def main():
    queries, gold = load_queries(), load_gold()
    dev = queries[queries.split == "dev"]
    runs = {os.path.basename(p)[:-len(".dev.parquet")]: read_run(p) for p in sorted(glob.glob(str(DATA / "runs/*.dev.parquet")))}
    qa = {q for q in dev.query_id if half(q) == "A" and q in gold}
    qb = {q for q in dev.query_id if half(q) == "B" and q in gold}
    sub = lambda r, qs: {q: v for q, v in r.items() if q in qs}  # noqa: E731
    runs_a = {s: sub(r, qa) for s, r in runs.items()}

    def r10(run, qs):
        return per_query(sub(run, qs), gold, queries, "dev")["recall@10"].mean()

    singles = {s: r10(r, qa) for s, r in runs_a.items()}
    start = max(singles, key=singles.get)
    weights, best = {start: 1.0}, singles[start]
    log = [{"step": 0, "weights": dict(weights), "dev_A_recall@10": round(best, 4)}]
    print(f"start {start}: dev-A R@10 {best:.4f}")
    while len(weights) < 6:
        trials = {}
        for s in runs_a:
            if s in weights:
                continue
            for w in (0.5, 1.0, 2.0):
                cand = {**weights, s: w}
                trials[(s, w)] = r10(rrf(runs_a, cand, k=60, depth=DEPTH), qa)
        (s, w), val = max(trials.items(), key=lambda kv: kv[1])
        if val - best < 0.002:
            break
        weights[s], best = w, val
        log.append({"step": len(log), "added": s, "weight": w, "dev_A_recall@10": round(val, 4)})
        print(f"+ {s} (w={w}): dev-A R@10 {val:.4f}")

    ks = {k: r10(rrf(runs_a, weights, k=k, depth=DEPTH), qa) for k in (10, 30, 60, 100)}
    k_best = max(ks, key=ks.get)
    print("k sweep on dev-A:", {k: round(v, 4) for k, v in ks.items()}, "-> k =", k_best)

    config = {"weights": weights, "k": k_best, "depth": DEPTH, "start_system": start, "backfill": start}
    (OUT / "fusion_config.json").write_text(json.dumps(config, indent=2))

    runs_b = {s: sub(r, qb) for s, r in runs.items()}
    fused_b = per_query(rrf(runs_b, weights, k=k_best, depth=DEPTH, backfill=start), gold, queries, "dev")
    start_b = per_query(runs_b[start], gold, queries, "dev")
    report = {
        "selection_log": log,
        "k_sweep_dev_A": ks,
        "dev_B_start": summary(start_b),
        "dev_B_fused": summary(fused_b),
        "dev_B_paired_recall@10": paired_bootstrap(start_b, fused_b, "recall@10"),
        "dev_B_paired_ndcg@10": paired_bootstrap(start_b, fused_b, "ndcg@10"),
    }
    (OUT / "fusion_selection.json").write_text(json.dumps(report, indent=2))
    print("dev-B start:", report["dev_B_start"]["all"])
    print("dev-B fused:", report["dev_B_fused"]["all"])
    print("dev-B paired R@10:", report["dev_B_paired_recall@10"])


if __name__ == "__main__":
    main()
