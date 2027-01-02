"""The agent's tools. Every result carries citation strings built from real data, and the final
diagnosis may only cite strings that some tool actually returned."""

from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession

from app import sensors
from app.graph.search import graph_enabled, search_across_manuals
from app.incidents import search_past_incidents
from app.rag.retrieval import get_manual_section, hybrid_search


def _tool(name: str, description: str, required: list[str], **props: str) -> dict:
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
            "required": required,
        },
    }


TOOLS = [
    _tool(
        "search_technical_documents",
        "Search the equipment manuals. Returns passages with citations. Use it first for "
        "troubleshooting steps, safety procedures and specifications.",
        ["query"],
        query="What to search for",
    ),
    _tool(
        "get_manual_section",
        "Read a whole section of one manual, once a search has shown which document and section.",
        ["document_id", "section"],
        document_id="document_id from a search result",
        section="Section or subsection name (partial match is fine)",
    ),
    _tool(
        "query_sensor_history",
        "Statistics, trend and anomalies of one sensor metric of a machine over a time range.",
        ["equipment_id", "metric", "start_time", "end_time"],
        equipment_id="Machine id",
        metric="e.g. temperature, vibration_rms, pressure",
        start_time="ISO 8601",
        end_time="ISO 8601",
    ),
    _tool(
        "search_past_incidents",
        "Earlier diagnoses a supervisor approved, found by meaning. Background, not proof.",
        ["query"],
        query="Symptom or failure description",
        equipment_id="Optional; the same machine ranks higher",
    ),
]
# Offered only when the knowledge graph is configured (NEO4J_URI); see app/graph/.
GRAPH_TOOL = _tool(
    "search_across_manuals",
    "Find the passages in every equipment manual that the knowledge graph links to a cause, "
    "symptom or part, e.g. all machines where misalignment or a blocked breather causes a fault.",
    ["query"],
    query="Cause, symptom or part to look up",
)
_SCHEMAS = {t["name"]: t["input_schema"] for t in [*TOOLS, GRAPH_TOOL]}
MAX_LENGTH = {"query": 500, "section": 200, "metric": 64, "equipment_id": 128}


def available_tools() -> list[dict]:
    return [*TOOLS, GRAPH_TOOL] if graph_enabled() else TOOLS


@dataclass
class ToolResult:
    output: dict
    citations: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    error: str | None = None


def validate(name: str, args: object) -> str | None:
    """Rejects arguments a confused or injected model might send. Returns an error message."""
    schema = _SCHEMAS.get(name)
    if schema is None:
        return f"Unknown tool: {name}"
    if not isinstance(args, dict):
        return "Arguments must be a JSON object"
    if unknown := sorted(set(args) - set(schema["properties"])):
        return f"Unknown argument(s): {', '.join(unknown)}"
    if missing := [k for k in schema["required"] if not args.get(k)]:
        return f"Missing argument(s): {', '.join(missing)}"
    for key, value in args.items():
        if not isinstance(value, str) or len(value) > MAX_LENGTH.get(key, 2000):
            return f"Argument {key} must be a string of reasonable length"
    for key in ("start_time", "end_time"):
        if key in args:
            try:
                datetime.fromisoformat(args[key].replace("Z", "+00:00"))
            except ValueError:
                return f"Argument {key} must be an ISO 8601 timestamp"
    return None


async def run_tool(name: str, args: dict, db: AsyncSession) -> ToolResult:
    if error := validate(name, args):
        return ToolResult({}, error=f"Invalid tool input: {error}")
    handler = {
        "search_technical_documents": _search,
        "get_manual_section": _section,
        "query_sensor_history": _sensor_history,
        "search_past_incidents": _past_incidents,
        "search_across_manuals": _across_manuals,
    }[name]
    try:
        return await handler(args, db)
    except Exception as exc:  # a failing tool becomes an error the model and the score see
        return ToolResult({}, error=f"Tool failed: {exc}")


def _passages(chunks, empty_message: str) -> ToolResult:
    if not chunks:
        return ToolResult({"results": [], "message": empty_message})
    return ToolResult(
        {
            "results": [
                {"citation": c.citation, "document_id": c.document_id, "excerpt": c.content}
                for c in chunks
            ]
        },
        citations=[c.citation for c in chunks],
        evidence=[
            {"type": "document_chunk", "citation": c.citation, "detail": c.content[:500]}
            for c in chunks
        ],
    )


async def _search(args: dict, db: AsyncSession) -> ToolResult:
    return _passages(await hybrid_search(db, args["query"]), "No relevant documentation found.")


async def _across_manuals(args: dict, db: AsyncSession) -> ToolResult:
    if not graph_enabled():
        return ToolResult({}, error="The knowledge graph is not configured (NEO4J_URI).")
    return _passages(
        await search_across_manuals(db, args["query"]), "The knowledge graph links nothing to this."
    )


async def _section(args: dict, db: AsyncSession) -> ToolResult:
    return _passages(
        await get_manual_section(db, args["document_id"], args["section"]), "Section not found."
    )


async def _sensor_history(args: dict, db: AsyncSession) -> ToolResult:
    def parse(key: str) -> datetime:
        return datetime.fromisoformat(args[key].replace("Z", "+00:00"))

    machine, metric = args["equipment_id"], args["metric"]
    readings = await sensors.query_history(
        db, machine, metric, parse("start_time"), parse("end_time")
    )
    if not readings:
        return ToolResult({"readings": [], "message": "No readings found for that range."})
    values = [r.value for r in readings]
    summary = sensors.summarize(values)
    trend = sensors.trend([r.recorded_at for r in readings], values)
    flagged = sensors.anomalies(values)
    citation = f"[{machine} sensor history, {metric}, {args['start_time']} to {args['end_time']}]"
    return ToolResult(
        {
            "reading_count": len(values),
            "summary": summary.__dict__,
            "trend": trend.__dict__ if trend else None,
            "anomalies": [
                {"recorded_at": readings[i].recorded_at.isoformat(), "value": values[i], "z": z}
                for i, z in flagged[:10]
            ],
        },
        citations=[citation],
        evidence=[
            {
                "type": "sensor_reading",
                "citation": citation,
                "detail": sensors.describe(metric, summary, trend, len(flagged)),
            }
        ],
    )


async def _past_incidents(args: dict, db: AsyncSession) -> ToolResult:
    found = await search_past_incidents(db, args["query"], args.get("equipment_id"))
    if not found:
        return ToolResult({"incidents": [], "message": "No similar approved incidents found."})
    evidence = []
    for _, d in found:
        citation = (
            f"[Past incident {d.id[:8]}, {d.equipment_id or 'unknown'}, {d.created_at:%Y-%m-%d}]"
        )
        evidence.append(
            {"type": "past_incident", "citation": citation, "detail": (d.summary or "")[:300]}
        )
    return ToolResult(
        {
            "note": "Supervisor-approved earlier diagnoses: background, not proof for this case.",
            "incidents": [
                {
                    "citation": e["citation"],
                    "similarity": score,
                    "question": d.question,
                    "summary": d.summary,
                    "top_causes": [c.get("cause") for c in d.possible_causes[:3]],
                }
                for e, (score, d) in zip(evidence, found, strict=True)
            ],
        },
        citations=[e["citation"] for e in evidence],
        evidence=evidence,
    )
