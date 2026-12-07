"""Does each retrieval stage help? Same questions through four configurations of the real pipeline.

    python -m evaluation.retrieval_ablation [questions.json]

Questions with `expected_sources` match on "file:Section > Subsection". Questions with `evidence`
(real two-column PDFs, whose section labels are unreliable) count a chunk as relevant when it comes
from `source_file` and contains every evidence phrase.
"""

import asyncio
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from app.db import SessionLocal
from app.rag.retrieval import load_chunks, rank
from evaluation import DATA
from evaluation.index import ensure_index
from evaluation.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank

TOP_K = 10
CONFIGS = {
    "bm25_only": {"use_dense": False, "use_bm25": True, "use_rerank": False},
    "dense_only": {"use_dense": True, "use_bm25": False, "use_rerank": False},
    "hybrid_rrf": {"use_dense": True, "use_bm25": True, "use_rerank": False},
    "hybrid_reranked": {"use_dense": True, "use_bm25": True, "use_rerank": True},
}


def _norm(text: str) -> str:
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).lower()


def _key(chunk) -> str:
    heading = chunk.section or ""
    if chunk.subsection:
        heading = f"{heading} > {chunk.subsection}"
    return f"{chunk.filename}:{heading}"


def _keys(chunks, item: dict, index: int) -> tuple[list[str], set[str]]:
    if "evidence" not in item:
        return [_key(c) for c in chunks], set(item["expected_sources"])
    hit = f"EVIDENCE:{index}"
    phrases = [_norm(e) for e in item["evidence"]]
    keys = []
    for c in chunks:
        is_hit = c.filename == item["source_file"] and all(p in _norm(c.content) for p in phrases)
        if not (is_hit and hit in keys):  # count the evidence once
            keys.append(hit if is_hit else _key(c))
    return keys, {hit}


async def run(path) -> dict:
    questions = json.loads(path.read_text())
    await ensure_index()
    async with SessionLocal() as db:
        corpus = await load_chunks(db)
    report = {}
    for name, flags in CONFIGS.items():
        pairs = [
            _keys(rank(item["question"], corpus, top_k=TOP_K, **flags), item, i)
            for i, item in enumerate(questions)
        ]

        def mean(fn, *k, pairs=pairs):
            return round(sum(fn(r, rel, *k) for r, rel in pairs) / len(pairs), 3)

        report[name] = {
            "mrr": mean(reciprocal_rank),
            **{f"recall@{k}": mean(recall_at_k, k) for k in (1, 3, 5)},
            "precision@1": mean(precision_at_k, 1),
            "ndcg@5": mean(ndcg_at_k, 5),
        }
    return {"questions": len(questions), "file": path.name, "by_config": report}


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "rag_questions.json"
    path = Path(arg) if Path(arg).exists() else DATA / "evaluation" / arg
    result = asyncio.run(run(path))
    print(f"\n{result['questions']} questions from {result['file']}")
    for name, m in result["by_config"].items():
        print(f"{name:<16}" + "  ".join(f"{k} {v:.3f}" for k, v in m.items()))
    out = DATA / "evaluation" / "results"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    (out / f"retrieval_ablation_{stamp}.json").write_text(json.dumps(result, indent=2))
