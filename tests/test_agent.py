from langgraph.types import Command

from app.agents.graph import build_graph
from app.agents.runner import run_diagnosis
from app.guardrails import UNSAFE_ACTION_FALLBACK
from app.ingestion.pipeline import ingest_pdf
from app.tools import run_tool
from tests.helpers import MANUAL, FakeModel


def _graph(db, model):
    return build_graph(model, lambda n, a: run_tool(n, a, db), approval_threshold=0.75)


async def test_supervisor_gathers_evidence_and_keeps_only_real_citations(db):
    await ingest_pdf(db, MANUAL)
    model = FakeModel(severity="low")
    graph = _graph(db, model)
    config = {"configurable": {"thread_id": "t1"}}
    await graph.ainvoke({"request": "Motor vibrates a lot"}, config)
    state = (await graph.aget_state(config)).values

    assert state["visited"] == ["documents"]
    diagnosis = state["diagnosis"]
    cited = diagnosis["possible_causes"][0]["supporting_citations"]
    assert cited and all(c in state["citations"] for c in cited)  # the invented one is gone
    assert any("did not match" in note for note in diagnosis["limitations"])
    assert diagnosis["sensor_findings"] == []  # "999 C" is in no evidence
    assert diagnosis["recommended_action"].startswith("[Urgency: soon]")


async def test_high_severity_pauses_for_approval_and_resumes(db):
    await ingest_pdf(db, MANUAL)
    graph = _graph(db, FakeModel(severity="critical"))
    config = {"configurable": {"thread_id": "t2"}}
    await graph.ainvoke({"request": "Smoke from the motor"}, config)
    paused = await graph.aget_state(config)
    assert paused.next == ("approval_gate",)

    await graph.ainvoke(Command(resume={"decision": "approved", "reviewer": "sam"}), config)
    done = await graph.aget_state(config)
    assert not done.next and done.values["approval"]["decision"] == "approved"


async def test_unsafe_advice_is_withheld_and_forces_review(db):
    await ingest_pdf(db, MANUAL)
    model = FakeModel(action="Bypass the thermal cut-out so the line keeps running.")
    diagnosis = await run_diagnosis(db, "Motor trips", requested_by="tech", model_call=model)
    assert diagnosis.status == "completed"
    assert diagnosis.recommended_action.endswith(UNSAFE_ACTION_FALLBACK)
    assert diagnosis.requires_approval


async def test_no_documents_means_low_confidence_and_review(db):
    diagnosis = await run_diagnosis(
        db, "Pump is noisy", requested_by="tech", model_call=FakeModel()
    )
    assert diagnosis.confidence < 0.75 and diagnosis.requires_approval


async def test_a_specialist_cannot_use_another_specialists_tool(db):
    from app.llm import ModelTurn, ToolCall

    class Sneaky(FakeModel):
        async def __call__(self, messages, system, tools=None):
            if system.startswith("You are the documents") and len(messages) == 1:
                return ModelTurn(tool_calls=[ToolCall("x", "query_sensor_history", {})])
            return await super().__call__(messages, system, tools)

    graph = _graph(db, Sneaky())
    config = {"configurable": {"thread_id": "t3"}}
    await graph.ainvoke({"request": "Pump noise"}, config)
    calls = (await graph.aget_state(config)).values["tool_calls"]
    assert calls[0]["error"] == "query_sensor_history is not one of your tools"
