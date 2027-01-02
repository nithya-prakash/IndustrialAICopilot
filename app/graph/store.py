"""The knowledge graph in Neo4j, through the official async driver.

    (:Entity {name, type})-[:MENTIONED_IN]->(:Passage {key})-[:IN]->(:Manual {filename})
    (:Entity)-[:CAUSES|AFFECTS|FIXED_BY|PART_OF|REQUIRES {passage, quote}]->(:Entity)

Search: a full-text index (English analyzer, so "fins" matches "fin") finds the entities a question
names; their passages count fully, passages of their direct neighbours count `hop_weight` times.
"""

import re

from app.graph.extract import RELATION_TYPES

SETUP = [
    "CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
    "CREATE CONSTRAINT passage_key IF NOT EXISTS FOR (p:Passage) REQUIRE p.key IS UNIQUE",
    "CREATE FULLTEXT INDEX entity_names IF NOT EXISTS FOR (e:Entity) ON EACH [e.name] "
    "OPTIONS {indexConfig: {`fulltext.analyzer`: 'english'}}",
]
LOAD = [
    (
        "passages",
        "UNWIND $rows AS r MERGE (p:Passage {key: r.key}) MERGE (m:Manual {filename: r.document}) "
        "MERGE (p)-[:IN]->(m)",
    ),
    ("entities", "UNWIND $rows AS r MERGE (e:Entity {name: r.name}) SET e.type = r.type"),
    (
        "mentions",
        "UNWIND $rows AS r MATCH (e:Entity {name: r.entity}), (p:Passage {key: r.passage}) "
        "MERGE (e)-[:MENTIONED_IN]->(p)",
    ),
]
# Relation types come from a fixed list (Cypher cannot take a relationship type as a parameter).
RELATE = (
    "UNWIND $rows AS r MATCH (a:Entity {name: r.source}), (b:Entity {name: r.target}) "
    "MERGE (a)-[x:REL_TYPE {passage: r.passage}]->(b) SET x.quote = r.quote"
)
SEARCH = """
CALL db.index.fulltext.queryNodes('entity_names', $q) YIELD node, score
WITH node, score ORDER BY score DESC LIMIT $seeds
CALL (node, score) {
  MATCH (node)-[:MENTIONED_IN]->(p:Passage) RETURN p, score AS s
  UNION ALL
  MATCH (node)-[r]-(:Entity)-[:MENTIONED_IN]->(p:Passage) WHERE type(r) <> 'MENTIONED_IN'
  RETURN p, score * $hop AS s
}
RETURN p.key AS key, sum(s) AS score ORDER BY score DESC, key LIMIT $limit
"""
_LUCENE_WORD = re.compile(r"[A-Za-z0-9]+")


def fulltext_query(text: str) -> str:
    """Plain words joined by OR, so no Lucene syntax from the question reaches the index."""
    return " OR ".join(dict.fromkeys(w.lower() for w in _LUCENE_WORD.findall(text)))


class Neo4jGraph:
    def __init__(self, uri: str, user: str, password: str):
        from neo4j import AsyncGraphDatabase  # optional dependency: requirements-graph.txt

        self._driver = AsyncGraphDatabase.driver(uri, auth=(user, password))

    async def close(self) -> None:
        await self._driver.close()

    async def load(self, graph: dict) -> dict[str, int]:
        """Replaces the stored graph with `graph` (the JSON written by scripts/build_graph.py)."""
        async with self._driver.session() as s:
            for statement in SETUP:
                await s.run(statement)
            await s.run("MATCH (n) WHERE n:Entity OR n:Passage OR n:Manual DETACH DELETE n")
            for key, statement in LOAD:
                await s.run(statement, rows=graph[key])
            for rel in RELATION_TYPES:
                rows = [r for r in graph["relations"] if r["relation"] == rel]
                await s.run(RELATE.replace("REL_TYPE", rel), rows=rows)
            await s.run("CALL db.awaitIndexes(60)")
            record = await (
                await s.run(
                    "MATCH (e:Entity) WITH count(e) AS entities "
                    "MATCH ()-[r]->() WHERE type(r) IN $types "
                    "RETURN entities, count(r) AS relations",
                    types=list(RELATION_TYPES),
                )
            ).single()
        return {"entities": record["entities"], "relations": record["relations"]}

    async def related_passages(self, question: str, *, limit: int, seeds: int, hop_weight: float):
        """(passage key, score) pairs, best first. Empty if the question names no known entity."""
        query = fulltext_query(question)
        if not query:
            return []
        async with self._driver.session() as s:
            result = await s.run(SEARCH, q=query, seeds=seeds, hop=hop_weight, limit=limit)
            return [(r["key"], r["score"]) async for r in result]
