import json
import os
from pathlib import Path

import pytest

from app.graph import passage_key
from app.graph.extract import RELATION_TYPES, merge, normalize, validate
from app.graph.store import fulltext_query
from app.ingestion.pipeline import ingest_pdf
from app.rag.retrieval import load_chunks
from app.tools import available_tools, run_tool

ROOT = Path(__file__).resolve().parent.parent
GRAPH = json.loads((ROOT / "data" / "graph" / "manual_graph.json").read_text())
MANUALS = [
    ROOT / "data" / "manuals" / "electric_motor_manual.pdf",
    *sorted((ROOT / "data" / "manuals" / "eval").glob("*.pdf")),
]
PASSAGE = "A discharge temperature above 120C points to a dirty cooler. Clean the cooler fins."
HEADING = "Troubleshooting > Compressor overheating"


def relation(source, target, quote, kind="CAUSES"):
    return {"source": source, "relation": kind, "target": target, "quote": quote}


def test_normalize_merges_plurals_and_case():
    assert normalize("Cooling Fins") == normalize("cooling fin") == "cooling fin"
    assert normalize("Batteries") == "battery"
    assert normalize("glass") == "glass" and normalize("gas") == "gas"


def test_keeps_only_relations_quoted_from_the_passage():
    raw = {
        "entities": [
            {"name": "dirty cooler", "type": "cause"},
            {"name": "discharge temperature", "type": "symptom"},
            {"name": "cooler fins", "type": "component"},
            {"name": "bearing", "type": "component"},
        ],  # not in the passage
        "relations": [
            relation(
                "dirty cooler",
                "discharge temperature",
                "A discharge temperature  above 120C points to a dirty cooler",
            ),  # spacing differs
            relation(
                "dirty cooler", "cooler fins", "Replace the cooler fins.", "FIXED_BY"
            ),  # invented
            relation("dirty cooler", "bearing", "points to a dirty cooler"),  # unknown entity
            relation("cooler fins", "discharge temperature", "Clean the cooler fins.", "AFFECTS"),
            relation(
                "dirty cooler", "discharge temperature", "points to a dirty cooler", "TRIGGERS"
            ),
        ],
    }
    entities, relations, dropped = validate(raw, PASSAGE, HEADING)
    assert {e["name"] for e in entities} == {"dirty cooler", "discharge temperature", "cooler fin"}
    assert [(r["source"], r["target"]) for r in relations] == [
        ("dirty cooler", "discharge temperature")
    ]
    assert dropped == {
        "entity_not_in_passage": 1,
        "quote_not_in_passage": 1,
        "relation_entity_unknown": 1,
        "entity_not_in_quote": 1,
        "bad_relation": 1,
    }


def test_bad_model_output_keeps_nothing():
    assert validate(None, PASSAGE, HEADING)[:2] == ([], [])
    assert validate({"entities": "x", "relations": [1]}, PASSAGE, HEADING)[:2] == ([], [])


def test_merge_gives_one_node_per_name():
    graph = merge(
        [
            {
                "key": "a.pdf:X",
                "entities": [{"name": "misalignment", "type": "cause"}],
                "relations": [],
            },
            {
                "key": "b.pdf:Y",
                "entities": [{"name": "misalignment", "type": "cause"}],
                "relations": [],
            },
            {
                "key": "c.pdf:Z",
                "entities": [{"name": "misalignment", "type": "symptom"}],
                "relations": [],
            },
        ]
    )
    assert graph["entities"] == [{"name": "misalignment", "type": "cause"}]
    assert {m["passage"] for m in graph["mentions"]} == {"a.pdf:X", "b.pdf:Y", "c.pdf:Z"}


def test_fulltext_query_passes_no_lucene_syntax():
    assert (
        fulltext_query('fins AND (name:x*) "oil"~2 -guard')
        == "fins OR and OR name OR x OR oil OR 2 OR guard"
    )
    assert fulltext_query("?!*") == ""


def test_committed_graph_is_consistent():
    names = {e["name"] for e in GRAPH["entities"]}
    passages = {p["key"] for p in GRAPH["passages"]}
    assert len(GRAPH["relations"]) > 0 and len({p["document"] for p in GRAPH["passages"]}) == 4
    for r in GRAPH["relations"]:
        assert r["source"] in names and r["target"] in names and r["passage"] in passages
        assert r["relation"] in RELATION_TYPES
    assert all(m["entity"] in names and m["passage"] in passages for m in GRAPH["mentions"])


async def test_every_committed_quote_is_in_its_passage(db):
    for manual in MANUALS:
        await ingest_pdf(db, manual)
    text = {passage_key(c): " ".join(c.content.split()).lower() for c in await load_chunks(db)}
    assert {p["key"] for p in GRAPH["passages"]} <= set(text)
    for r in GRAPH["relations"]:
        assert " ".join(r["quote"].split()).lower() in text[r["passage"]], r


async def test_graph_tool_is_off_without_neo4j(db):
    assert "search_across_manuals" not in {t["name"] for t in available_tools()}
    result = await run_tool("search_across_manuals", {"query": "misalignment"}, db)
    assert result.error and "not configured" in result.error


async def test_graph_tool_cites_real_passages(db, monkeypatch):
    for manual in MANUALS:
        await ingest_pdf(db, manual)
    chunks = await load_chunks(db)

    async def fake_graph(question, corpus, top_k):  # stands in for Neo4j
        return [c for c in corpus if "overheating" in (c.subsection or "").lower()][:top_k]

    monkeypatch.setattr("app.tools.graph_enabled", lambda: True)
    monkeypatch.setattr("app.graph.search.graph_rank", fake_graph)
    assert "search_across_manuals" in {t["name"] for t in available_tools()}
    result = await run_tool("search_across_manuals", {"query": "overheating"}, db)
    assert result.error is None and len({c.split(",")[0] for c in result.citations}) == 4
    assert set(result.citations) <= {c.citation for c in chunks}


# Against a real Neo4j: runs only when NEO4J_TEST_URI is set (CI starts one). It replaces the graph.
neo4j_test = pytest.mark.skipif(
    not os.environ.get("NEO4J_TEST_URI"), reason="NEO4J_TEST_URI not set"
)


@pytest.fixture
async def neo4j_graph():
    pytest.importorskip("neo4j")
    from app.graph.store import Neo4jGraph

    graph = Neo4jGraph(
        os.environ["NEO4J_TEST_URI"],
        os.environ.get("NEO4J_TEST_USER", "neo4j"),
        os.environ["NEO4J_TEST_PASSWORD"],
    )
    yield graph
    await graph.close()


@neo4j_test
async def test_neo4j_load_is_repeatable(neo4j_graph):
    first = await neo4j_graph.load(GRAPH)
    assert first == await neo4j_graph.load(GRAPH)
    assert first["entities"] == len(GRAPH["entities"])
    assert first["relations"] == len(
        {(r["source"], r["relation"], r["target"], r["passage"]) for r in GRAPH["relations"]}
    )


@neo4j_test
async def test_neo4j_finds_passages_across_manuals(neo4j_graph):
    await neo4j_graph.load(GRAPH)
    shared = [
        e["name"]
        for e in GRAPH["entities"]
        if len({m["passage"].split(":")[0] for m in GRAPH["mentions"] if m["entity"] == e["name"]})
        > 1
    ]
    assert shared, "some entity should appear in more than one manual"
    pairs = await neo4j_graph.related_passages(shared[0], limit=20, seeds=8, hop_weight=0.5)
    assert len({key.split(":")[0] for key, _ in pairs}) > 1
    assert (
        await neo4j_graph.related_passages(
            '"unbalanced (quote AND ~', limit=5, seeds=8, hop_weight=0.5
        )
        is not None
    )
