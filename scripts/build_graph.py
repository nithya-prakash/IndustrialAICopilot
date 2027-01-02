"""Builds the knowledge graph of the four sample manuals and loads it into Neo4j.

    python scripts/build_graph.py extract   # model reads each passage -> manual_graph.json
    python scripts/build_graph.py load      # that file -> Neo4j at NEO4J_URI

`extract` needs a model (LLM_* settings) and uses the evaluation index, not the app's database. Its
output is committed, so loading, the tests and the evaluation need no model.
"""

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import evaluation  # noqa: E402,F401  (points the database at the evaluation index)
from app.agents.graph import RETRY_NUDGE, AgentError, parse_json  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import SessionLocal  # noqa: E402
from app.graph import SAMPLE_MANUALS, passage_key  # noqa: E402
from app.graph.extract import EXTRACTION_PROMPT, merge, validate  # noqa: E402
from app.graph.store import Neo4jGraph  # noqa: E402
from app.llm import LLMError, call_model  # noqa: E402
from app.rag.retrieval import load_chunks  # noqa: E402
from evaluation.index import ensure_index  # noqa: E402

OUT = ROOT / "data" / "graph" / "manual_graph.json"


async def extract_one(heading: str, text: str) -> dict | None:
    messages = [{"role": "user", "content": f"Heading: {heading}\nPassage:\n{text}"}]
    for attempt in range(4):
        try:
            turn = await call_model(messages, EXTRACTION_PROMPT)
        except LLMError as exc:  # rate limits on free tiers: wait and retry
            print(f"  model error ({exc}); retrying in 20 s")
            await asyncio.sleep(20)
            continue
        try:
            return parse_json(turn.text)
        except AgentError:
            if attempt:
                return None
            messages += [
                {"role": "assistant", "content": turn.text},
                {"role": "user", "content": RETRY_NUDGE},
            ]
    return None


async def extract() -> None:
    await ensure_index()
    async with SessionLocal() as db:
        chunks = [c for c in await load_chunks(db) if c.filename in SAMPLE_MANUALS]
    per_passage, dropped, attempts = [], Counter(), Counter()
    for i, c in enumerate(sorted(chunks, key=passage_key), start=1):
        heading = " > ".join(p for p in [c.section, c.subsection] if p)
        attempt, entities = 0, []
        while not entities and attempt < 3:  # answers vary between runs; retry when none survive
            attempt += 1
            raw = await extract_one(heading, c.content)
            entities, relations, why = validate(raw, c.content, heading)
            dropped += why
        attempts[attempt] += 1
        per_passage.append({"key": passage_key(c), "entities": entities, "relations": relations})
        print(
            f"{i:>2}/{len(chunks)} {passage_key(c)}: "
            f"{len(entities)} entities, {len(relations)} relations (attempt {attempt})"
        )
    graph = merge(per_passage)
    s = get_settings()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "source": f"scripts/build_graph.py extract, {s.llm_provider} {s.llm_model}",
                "passages": [{"key": passage_key(c), "document": c.filename} for c in chunks],
                **graph,
                "dropped": dict(sorted(dropped.items())),
                "passages_by_attempts": {str(k): v for k, v in sorted(attempts.items())},
            },
            indent=1,
        )
        + "\n"
    )
    print(
        f"wrote {OUT.relative_to(ROOT)}: {len(graph['entities'])} entities, "
        f"{len(graph['relations'])} relations; dropped {dict(dropped)}"
    )


async def load() -> None:
    s = get_settings()
    if not s.neo4j_uri:
        sys.exit("Set NEO4J_URI (and NEO4J_PASSWORD) first.")
    graph = Neo4jGraph(s.neo4j_uri, s.neo4j_user, s.neo4j_password)
    try:
        print("loaded", await graph.load(json.loads(OUT.read_text())))
    finally:
        await graph.close()


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command not in ("extract", "load"):
        sys.exit(__doc__)
    asyncio.run(extract() if command == "extract" else load())
