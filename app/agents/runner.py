"""Runs the graph for one question, stores the result, and resumes paused approvals.

The graph's thread id is the diagnosis id, so a paused approval is found again from the diagnosis.
"""

import json
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from sqlalchemy.ext.asyncio import AsyncSession

from app import tracing
from app.agents.graph import build_graph
from app.config import get_settings
from app.db import Diagnosis
from app.llm import LLMError, call_model
from app.tools import run_tool

_checkpointer = None


async def get_checkpointer():
    global _checkpointer
    if _checkpointer is None:
        path = get_settings().checkpoint_path
        if not path:
            _checkpointer = MemorySaver()
        else:
            import aiosqlite
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

            _checkpointer = AsyncSqliteSaver(await aiosqlite.connect(path))
    return _checkpointer


async def _graph(db: AsyncSession, model_call):
    return build_graph(
        tracing.traced_model(model_call),
        tracing.traced_tool(lambda name, args: run_tool(name, args, db)),
        approval_threshold=get_settings().confidence_approval_threshold,
        checkpointer=await get_checkpointer(),
    )


def request_text(question: str, equipment_id: str | None, readings: dict | None) -> str:
    lines = [f"Technician question: {question}"]
    if equipment_id:
        lines.append(f"Equipment ID: {equipment_id}")
    if readings:
        lines.append(f"Current sensor readings from the technician: {json.dumps(readings)}")
    return "\n".join(lines)


async def run_diagnosis(
    db: AsyncSession,
    question: str,
    *,
    requested_by: str,
    equipment_id: str | None = None,
    readings: dict[str, float] | None = None,
    model_call=None,
) -> Diagnosis:
    diagnosis = Diagnosis(
        id=str(uuid.uuid4()),
        requested_by=requested_by,
        equipment_id=equipment_id,
        question=question,
    )
    config = {"configurable": {"thread_id": diagnosis.id}}
    graph = await _graph(db, model_call or call_model)
    request = request_text(question, equipment_id, readings)
    with tracing.observe(
        "diagnosis", diagnosis.id, as_type="agent", input=request, metadata={"id": diagnosis.id}
    ) as trace:
        try:
            await graph.ainvoke({"request": request}, config)
            state = (await graph.aget_state(config)).values
            result = state.get("diagnosis") or {
                "status": "failed",
                "error": "No diagnosis produced",
            }
        except LLMError as exc:
            state, result = {}, {"status": "failed", "error": str(exc)}
        if trace:
            keys = ("status", "error", "confidence", "severity", "requires_approval")
            trace.update(output={k: result.get(k) for k in keys})

    diagnosis.status = result["status"]
    diagnosis.error = result.get("error")
    diagnosis.evidence = state.get("evidence", [])
    diagnosis.tool_calls = state.get("tool_calls", [])
    if result["status"] == "completed":
        for key in (
            "summary",
            "possible_causes",
            "sensor_findings",
            "recommended_action",
            "recommended_checks",
            "confidence",
            "severity",
            "limitations",
        ):
            setattr(diagnosis, key, result[key])
        diagnosis.requires_approval = result["requires_approval"]
    db.add(diagnosis)
    await db.commit()
    return diagnosis


async def resume(db: AsyncSession, diagnosis_id: str, decision: str, reviewer: str) -> bool:
    """Completes a paused graph with the reviewer's decision. False if nothing was paused."""
    config = {"configurable": {"thread_id": diagnosis_id}}
    graph = await _graph(db, call_model)
    if not (await graph.aget_state(config)).next:
        return False
    with tracing.observe("approval", diagnosis_id, input={"decision": decision}):
        await graph.ainvoke(Command(resume={"decision": decision, "reviewer": reviewer}), config)
    return True
