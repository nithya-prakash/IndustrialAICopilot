import pytest

from app import tracing
from app.agents.runner import resume, run_diagnosis
from app.ingestion.pipeline import ingest_pdf
from tests.helpers import MANUAL, FakeModel


def test_tracing_is_off_without_keys():
    assert tracing.client() is None
    model = FakeModel()
    assert tracing.traced_model(model) is model


@pytest.fixture(scope="module")
def langfuse():
    pytest.importorskip("langfuse")
    from langfuse import Langfuse
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key="pk-lf-test",
        secret_key="sk-lf-test",
        base_url="http://127.0.0.1:9",  # nothing is sent: spans go to the exporter
        span_exporter=exporter,
    )
    client.exporter = exporter
    yield client
    client.shutdown()


@pytest.fixture
def spans(langfuse, monkeypatch):
    monkeypatch.setattr(tracing, "client", lambda: langfuse)
    langfuse.exporter.clear()

    def finished():
        langfuse.flush()
        return langfuse.exporter.get_finished_spans()

    return finished


def _type(span):
    return span.attributes["langfuse.observation.type"]


async def test_diagnosis_and_approval_share_one_trace(db, spans):
    await ingest_pdf(db, MANUAL)
    diagnosis = await run_diagnosis(
        db, "Smoke from the motor", requested_by="tech", model_call=FakeModel(severity="critical")
    )
    assert diagnosis.requires_approval
    assert await resume(db, diagnosis.id, "approved", "sam")

    recorded = spans()
    trace_ids = {span.context.trace_id for span in recorded}
    assert len(trace_ids) == 1  # the approval came later but joined the diagnosis trace
    by_name = {span.name: span for span in recorded}
    assert _type(by_name["diagnosis"]) == "agent"
    assert (
        by_name["approval"].attributes["langfuse.observation.input"] == '{"decision": "approved"}'
    )
    generations = [s for s in recorded if _type(s) == "generation"]
    tools = [s for s in recorded if _type(s) == "tool"]
    assert generations and tools
    span_ids = {span.context.span_id for span in recorded}
    assert all(span.parent.span_id in span_ids for span in generations + tools)  # nested
    assert (
        '"requires_approval": true'
        in by_name["diagnosis"].attributes["langfuse.observation.output"]
    )


async def test_reviewer_and_requester_names_are_not_sent(db, spans):
    diagnosis = await run_diagnosis(
        db, "Pump is noisy", requested_by="tech-anna", model_call=FakeModel()
    )
    await resume(db, diagnosis.id, "rejected", "reviewer-bob")
    text = str([dict(span.attributes) for span in spans()])
    assert "tech-anna" not in text and "reviewer-bob" not in text
