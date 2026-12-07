"""Weighted reciprocal-rank fusion (RRF) of released retrieval runs.

score(family) = sum over systems s of  w_s / (k + rank_s(family)),  rank starting at 1.

Families a system did not return contribute nothing for that system. Each system's list is
truncated to `depth` before fusion, which keeps fusion cheap and limits noise from deep ranks.
"""
import hashlib


def dedup_top(ranked, depth):
    seen, out = set(), []
    for f in ranked:
        if f not in seen:
            seen.add(f)
            out.append(f)
            if len(out) == depth:
                break
    return out


def rrf(runs, weights, k=60, depth=200, out_len=1000, backfill=None):
    """runs: {system: {query_id: [family ids]}}; weights: {system: w}. Returns {query_id: [family ids]}.

    backfill: optional system whose remaining ranking is appended after the fused families, so the
    list still reaches out_len (fusing only the top `depth` of each system would otherwise shorten it
    and lower recall@1000). It never changes the order of the fused part.
    """
    qids = set().union(*(runs[s].keys() for s in weights))
    fused = {}
    for q in qids:
        score = {}
        for s, w in weights.items():
            for r, f in enumerate(dedup_top(runs[s].get(q, []), depth), start=1):
                score[f] = score.get(f, 0.0) + w / (k + r)
        ranked = sorted(score, key=score.get, reverse=True)
        if backfill:
            seen = set(ranked)
            ranked += [f for f in dedup_top(runs[backfill].get(q, []), out_len) if f not in seen]
        fused[q] = ranked[:out_len]
    return fused


def half(query_id, salt="prior-art-triage"):
    """Deterministic split of dev queries into halves 'A' (select) and 'B' (check)."""
    h = hashlib.sha256((salt + query_id).encode()).digest()[0]
    return "A" if h % 2 == 0 else "B"
