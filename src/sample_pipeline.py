"""End-to-end prior-art search built from scratch on the benchmark's 10,000-document sample.

Three retrievers, two query views:
  * BM25 (keyword search, stemmed, English stop words removed) over each document's full text
  * dense: a small general-purpose embedding model (bge-small-en-v1.5), first 512 tokens per text
  * hybrid: reciprocal-rank fusion of the two (k = 60, equal weights, fixed in advance)
  query views: "full" = title + abstract + all claims (the benchmark's query text);
               "claim1" = the first independent claim only, which is what an examiner tests first.

The benchmark's search rules are applied: a query's own family is never returned, and a
document is a candidate only if its family was published before the query's priority date.

Note: the sample holds every relevant family of its 1,000 dev queries plus random distractors,
so it is far easier than the 250,367-family pool. Use it to compare methods, not to compare
with the published pool numbers.
"""
import json

import bm25s
import numpy as np
import pyarrow.parquet as pq
import Stemmer

from fusion import rrf
from scoring import DATA, load_gold, per_query, summary

OUT = DATA.parent / "results"
CACHE = DATA.parent / ".cache"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
TOP = 1000


def load():
    corpus = pq.read_table(DATA / "sample/corpus.parquet",
                           columns=["family_id", "family_earliest_publication_date", "text"]).to_pandas()
    queries = pq.read_table(DATA / "sample/queries.parquet",
                            columns=["query_id", "source", "split", "family_id", "priority_date", "text", "claims"]).to_pandas()
    queries["claim1"] = [next((c["text"] for c in claims if c["is_independent"]), "") for claims in queries["claims"]]
    gold = load_gold(qrels_path=DATA / "sample/qrels.parquet")
    return corpus, queries, gold


def rank(scores, corpus, queries):
    """Apply the benchmark's filters to a [n_queries, n_docs] score matrix; return {query_id: [family ids]}."""
    fam = corpus["family_id"].to_numpy()
    pub = corpus["family_earliest_publication_date"].to_numpy()
    run = {}
    for i, q in enumerate(queries.itertuples()):
        s = scores[i].astype(np.float64).copy()
        s[(fam == q.family_id) | (pub >= q.priority_date)] = -np.inf
        top = np.argsort(-s)[:TOP]
        run[q.query_id] = [int(fam[j]) for j in top if np.isfinite(s[j])]
    return run


def bm25_scores(corpus, query_texts):
    stemmer = Stemmer.Stemmer("english")
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize(corpus["text"].tolist(), stopwords="en", stemmer=stemmer))
    q_tokens = bm25s.tokenize(query_texts, stopwords="en", stemmer=stemmer)
    # Retrieve over the whole sample so the filters can be applied afterwards.
    docs, scores = retriever.retrieve(q_tokens, k=len(corpus))
    full = np.zeros((len(query_texts), len(corpus)), dtype=np.float32)
    np.put_along_axis(full, docs, scores, axis=1)
    return full


def dense_scores(corpus, query_texts, view):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)
    model.max_seq_length = 512
    CACHE.mkdir(exist_ok=True)
    doc_path = CACHE / "sample_docs_bge-small.npy"
    if doc_path.exists():
        d = np.load(doc_path)
    else:
        d = model.encode(corpus["text"].tolist(), batch_size=16, normalize_embeddings=True, show_progress_bar=True)
        np.save(doc_path, d)
    q = model.encode(query_texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
    return q @ d.T


def main():
    corpus, queries, gold = load()
    results, runs = {}, {}
    for view in ("full", "claim1"):
        texts = queries["text" if view == "full" else "claim1"].tolist()
        runs[f"bm25/{view}"] = rank(bm25_scores(corpus, texts), corpus, queries)
        runs[f"dense/{view}"] = rank(dense_scores(corpus, texts, view), corpus, queries)
        runs[f"hybrid/{view}"] = rrf({"b": runs[f"bm25/{view}"], "d": runs[f"dense/{view}"]}, {"b": 1.0, "d": 1.0},
                                     k=60, depth=TOP)
    for name, run in runs.items():
        df = per_query(run, gold, queries, "dev")
        s = summary(df, ("recall@10", "recall@100", "ndcg@10", "mrr@10", "hit@10"))
        s["all"]["median_docs_to_first_hit"] = float(df["docs_to_first_hit"].median())
        results[name] = s
        print(f"{name:14s} R@10 {s['all']['recall@10']:.3f}  R@100 {s['all']['recall@100']:.3f}  "
              f"nDCG@10 {s['all']['ndcg@10']:.3f}  hit@10 {s['all']['hit@10']:.3f}  (n={s['all']['queries']})")
    OUT.mkdir(exist_ok=True)
    (OUT / "sample_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
