"""Does the knowledge graph find more of the passages a cross-manual question needs?

    python -m evaluation.graph_eval   # needs NEO4J_URI and the loaded graph (build_graph.py load)

Four rankings: hybrid search with reranking over all documents (what the app uses); the same over
only the four manuals the graph covers (the fair control, since the graph can only return those);
the graph alone; and hybrid plus graph, fused with Reciprocal Rank Fusion. Two question sets:
- cross_manual_questions.json: answers spread over 2 to 4 passages in different manuals.
- rag_questions.json: one answer passage each, to check that the graph does not hurt them.
"""

import asyncio
import json
from datetime import UTC, datetime

from app.db import SessionLocal
from app.graph import SAMPLE_MANUALS, passage_key
from app.graph.search import fuse, get_graph, graph_rank
from app.rag.retrieval import load_chunks, rank
from evaluation import DATA
from evaluation.index import ensure_index
from evaluation.metrics import recall_at_k, reciprocal_rank

TOP_K = 10
SETS = ("cross_manual_questions.json", "rag_questions.json")


def scores(ranked: list[str], gold: set[str]) -> dict:
    return {
        "recall@5": recall_at_k(ranked, gold, 5),
        "recall@10": recall_at_k(ranked, gold, 10),
        "all_found@10": float(gold <= set(ranked[:10])),
        "mrr": reciprocal_rank(ranked, gold),
    }


async def run() -> dict:
    await ensure_index()
    async with SessionLocal() as db:
        corpus = await load_chunks(db)
    manuals = [c for c in corpus if c.filename in SAMPLE_MANUALS]
    report = {}
    for name in SETS:
        questions = json.loads((DATA / "evaluation" / name).read_text())
        rows = {}
        for item in questions:
            gold = set(item["expected_sources"])
            hybrid = rank(item["question"], corpus, top_k=TOP_K)
            in_manuals = rank(item["question"], manuals, top_k=TOP_K)
            graph = await graph_rank(item["question"], corpus, TOP_K)
            for config, ranked in (
                ("hybrid_reranked", hybrid),
                ("hybrid_manuals_only", in_manuals),
                ("graph_only", graph),
                ("hybrid_plus_graph", fuse(hybrid, graph, top_k=TOP_K)),
                ("manuals_only_plus_graph", fuse(in_manuals, graph, top_k=TOP_K)),
            ):
                key_list = [passage_key(c) for c in ranked]
                rows.setdefault(config, []).append(scores(key_list, gold))
        report[name] = {
            "questions": len(questions),
            **{
                config: {k: round(sum(r[k] for r in rs) / len(rs), 3) for k in rs[0]}
                for config, rs in rows.items()
            },
        }
    return report


async def main() -> None:
    try:
        report = await run()
    finally:
        await get_graph().close()
    for name, r in report.items():
        print(f"\n{name} ({r['questions']} questions)")
        for config, m in r.items():
            if config != "questions":
                print(f"  {config:<18}" + "  ".join(f"{k} {v:.3f}" for k, v in m.items()))
    out = DATA / "evaluation" / "results"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    (out / f"graph_eval_{stamp}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
