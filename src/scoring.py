"""Scoring for Patent Mechanics Prior-Art Bench v1, following the benchmark's rules exactly.

Rules (from the benchmark's reference evaluate.py, Apache-2.0):
  * the unit is a patent family; a family listed twice in a ranking keeps its best rank;
  * gold = qrels rows with keep AND date_ok, graded 3 (X: relevant alone) or 2 (Y: in combination);
  * only queries with at least one gold family are scored;
  * metrics: recall@10/100/1000, nDCG@10 with gain = grade, MRR@10.

On top of those, `docs_to_first_hit` measures examiner workload: how many results an examiner reads
before reaching the first cited reference (capped at the list length when nothing is found).
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parent.parent / "data"
METRICS = ("recall@10", "recall@100", "recall@1000", "ndcg@10", "mrr@10")


def load_queries(data=DATA):
    return pq.read_table(data / "queries/queries.parquet",
                         columns=["query_id", "source", "split", "family_id", "priority_date", "cpc_current"]).to_pandas()


def load_gold(data=DATA, qrels_path=None):
    """{query_id: {family_id: grade}} using only the rows the benchmark scores."""
    q = pq.read_table(qrels_path or data / "qrels/qrels.parquet",
                      columns=["query_id", "family_id", "grade", "keep", "date_ok"]).to_pandas()
    q = q[q["keep"] & q["date_ok"]]
    gold = {}
    for qid, fam, grade in zip(q["query_id"], q["family_id"], q["grade"]):
        gold.setdefault(qid, {})[int(fam)] = int(grade)
    return gold


def read_run(path):
    """{query_id: [family_id, ...]} in rank order."""
    t = pq.read_table(path, columns=["query_id", "family_ids"])
    return dict(zip(t.column("query_id").to_pylist(), t.column("family_ids").to_pylist()))


def score_query(ranked, gold):
    seen, dedup = set(), []
    for f in ranked:
        if f not in seen:
            seen.add(f)
            dedup.append(f)
    pos = {f: i for i, f in enumerate(dedup) if f in gold}
    m = {}
    for k in (10, 100, 1000):
        m[f"recall@{k}"] = sum(1 for f in gold if pos.get(f, 1 << 30) < k) / len(gold)
        m[f"hit@{k}"] = float(any(i < k for i in pos.values()))
    dcg = sum(gold[f] / math.log2(i + 2) for f, i in pos.items() if i < 10)
    ideal = sum(v / math.log2(i + 2) for i, v in enumerate(sorted(gold.values(), reverse=True)[:10]))
    m["ndcg@10"] = dcg / ideal if ideal else 0.0
    first = min(pos.values()) if pos else None
    m["mrr@10"] = 1.0 / (first + 1) if first is not None and first < 10 else 0.0
    m["docs_to_first_hit"] = (first + 1) if first is not None else len(dedup)
    m["found_any"] = float(first is not None)
    return m


def per_query(run, gold, queries, split):
    """DataFrame with one row per scored query of `split` and one column per metric."""
    meta = queries.set_index("query_id")
    rows = []
    for qid, ranked in run.items():
        if qid not in gold or qid not in meta.index or meta.at[qid, "split"] != split:
            continue
        rows.append({"query_id": qid, "source": meta.at[qid, "source"], **score_query(ranked, gold[qid])})
    return pd.DataFrame(rows).set_index("query_id")


def summary(pq_df, metrics=METRICS):
    out = {"all": pq_df[list(metrics)].mean().round(4).to_dict() | {"queries": len(pq_df)}}
    for src, g in pq_df.groupby("source"):
        out[src] = g[list(metrics)].mean().round(4).to_dict() | {"queries": len(g)}
    return out


def paired_bootstrap(a, b, metric="recall@10", n_boot=2000, seed=0):
    """Mean of (b - a) over common queries and its 95% percentile interval."""
    common = sorted(set(a.index) & set(b.index))
    d = (b.loc[common, metric] - a.loc[common, metric]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return {"n": len(d), "diff": round(float(d.mean()), 4),
            "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]}
