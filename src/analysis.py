"""Dev-split analysis for the README. Uses dev only; the test split is scored once in score_test.py.

Writes:
  figures/systems_r10.png      recall@10 of every released system, the fusion, and the union-of-top-10s ceiling
  figures/examiner_workload.png share of queries with a cited reference found within the first n documents
  results/dev_analysis.json    the numbers behind both, plus recall@10 by citation grade (X vs Y)
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from fusion import rrf
from scoring import DATA, load_gold, load_queries, per_query, read_run

OUT = DATA.parent
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"


def grade_recall(run, gold, qids, k=10):
    """Mean recall@k computed separately over X (grade 3) and Y (grade 2) citations."""
    out = {}
    for g, name in ((3, "X"), (2, "Y")):
        vals = []
        for q in qids:
            want = {f for f, v in gold[q].items() if v == g}
            if want:
                top = set(list(dict.fromkeys(run.get(q, [])))[:k])
                vals.append(len(want & top) / len(want))
        out[name] = {"recall@10": round(float(np.mean(vals)), 4), "queries": len(vals)}
    return out


def main():
    cfg = json.loads((OUT / "results/fusion_config.json").read_text())
    queries, gold = load_queries(), load_gold()
    names = sorted(p.name.removesuffix(".dev.parquet") for p in (DATA / "runs").glob("*.dev.parquet"))
    runs = {n: read_run(DATA / f"runs/{n}.dev.parquet") for n in names}
    fused = rrf({s: runs[s] for s in cfg["weights"]}, cfg["weights"], k=cfg["k"], depth=cfg["depth"],
                backfill=cfg["backfill"])

    pq = {n: per_query(r, gold, queries, "dev") for n, r in runs.items()}
    pq["fusion"] = per_query(fused, gold, queries, "dev")
    qids = list(pq["fusion"].index)
    r10 = {n: round(float(d["recall@10"].mean()), 4) for n, d in pq.items()}

    # ceiling: a reference counts if ANY released system has it in its top 10
    union = np.mean([len(set(gold[q]) & {f for r in runs.values() for f in list(dict.fromkeys(r.get(q, [])))[:10]})
                     / len(gold[q]) for q in qids])

    best = cfg["start_system"]
    show = {"BM25": "bm25", "Best released system": best, "Fusion (this repo)": "fusion"}
    workload = {}
    for label, n in show.items():
        d = pq[n]["docs_to_first_hit"].where(pq[n]["found_any"] > 0, np.inf)
        workload[label] = {"median": float(np.median(d)),
                           **{f"found_within_{n_}": round(float((d <= n_).mean()), 4) for n_ in (1, 3, 5, 10, 20, 50)}}

    grades = {label: grade_recall(fused if n == "fusion" else runs[n], gold, qids) for label, n in show.items()}
    res = {"split": "dev", "queries": len(qids), "recall@10": r10, "union_top10_ceiling": round(float(union), 4),
           "examiner_workload": workload, "recall@10_by_grade": grades}
    (OUT / "results/dev_analysis.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    figs = OUT / "figures"
    figs.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: horizontal bars
    order = sorted(r10, key=r10.get)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    colors = [ORANGE if n == "fusion" else BLUE if n == best else "#b3b3b3" for n in order]
    ax.barh(range(len(order)), [r10[n] for n in order], color=colors, height=0.72)
    for i, n in enumerate(order):
        ax.text(r10[n] + 0.006, i, f"{r10[n]:.3f}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(order)), [("fusion (this repo)" if n == "fusion" else n) for n in order], fontsize=8.5)
    ax.axvline(union, color=INK, lw=1.2, ls="--")
    ax.text(union + 0.006, 3, f"ceiling:\nunion of all\n14 top-10 lists\n{union:.3f}", ha="left", va="center",
            fontsize=8.5, color=INK)
    ax.set_xlim(0, 0.85)
    ax.set_xlabel("recall@10 on dev (4,561 queries)")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Each system finds different references",
                 fontsize=10.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(figs / "systems_r10.png", dpi=160)

    # Figure 2: share of queries solved within n documents
    ns = np.arange(1, 51)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for (label, n), c in zip(show.items(), ("#9c9c9c", BLUE, ORANGE)):
        d = pq[n]["docs_to_first_hit"].where(pq[n]["found_any"] > 0, np.inf).to_numpy()
        y = [(d <= x).mean() for x in ns]
        ax.plot(ns, y, color=c, lw=2, label=label)
    ax.set_xlim(1, 50)
    ax.set_ylim(0, 1)
    ax.set_xlabel("documents an examiner reads, in ranked order")
    ax.set_ylabel("share of queries with a cited reference found")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax.set_title("How many documents until the first examiner-cited reference?",
                 fontsize=10.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(figs / "examiner_workload.png", dpi=160)


if __name__ == "__main__":
    main()
