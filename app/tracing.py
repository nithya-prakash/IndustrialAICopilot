"""Optional Langfuse tracing.

One trace per diagnosis: a generation for every model call (prompt, reply, tokens) and a
span for every tool call. The reviewer's approval decision is added to the same trace
later, because the trace id is derived from the diagnosis id.

Off unless LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set; then it needs
`pip install -r requirements-tracing.txt`. Traces contain the technician's question,
sensor readings, manual passages and answers, so point LANGFUSE_BASE_URL at a
self-hosted Langfuse to keep them on site. Names of technicians and reviewers are not
sent; they stay in the database.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from functools import lru_cache
from typing import Any

from app.config import get_settings


@lru_cache
def client():
    """The Langfuse client, or None when tracing is off."""
    settings = get_settings()
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return None
    from langfuse import Langfuse

    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=settings.langfuse_base_url,
    )


@contextmanager
def observe(name: str, diagnosis_id: str | None = None, **fields: Any) -> Iterator[Any]:
    """A Langfuse observation around the block; yields None when tracing is off."""
    langfuse = client()
    if langfuse is None:
        yield None
        return
    if diagnosis_id:
        fields["trace_context"] = {"trace_id": langfuse.create_trace_id(seed=diagnosis_id)}
    with langfuse.start_as_current_observation(name=name, **fields) as observation:
        yield observation


def traced_model(model_call):
    if client() is None:
        return model_call
    model = get_settings().llm_model

    async def call(messages, system, tools=None):
        with observe(
            "model",
            as_type="generation",
            model=model,
            input={"system": system, "messages": messages},
            metadata={"tools": [t["name"] for t in tools or []]},
        ) as generation:
            turn = await model_call(messages, system, tools)
            generation.update(
                output={"text": turn.text, "tool_calls": [asdict(c) for c in turn.tool_calls]},
                usage_details=turn.usage or None,
            )
            return turn

    return call


def traced_tool(run_tool):
    if client() is None:
        return run_tool

    async def call(name, args):
        with observe(name, as_type="tool", input=args) as span:
            result = await run_tool(name, args)
            span.update(output=asdict(result), level="ERROR" if result.error else "DEFAULT")
            return result

    return call
