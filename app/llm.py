"""One model call, with tools, for Anthropic or any OpenAI-compatible API (Groq, Gemini, Ollama).

The agent always builds messages in Anthropic's shape; `_to_openai` translates them at the boundary.
"""

import json
from dataclasses import dataclass, field

from app.config import get_settings

FINAL_ANSWER_NUDGE = "Reply now with ONLY the final JSON object as plain text. Do not call a tool."


class LLMError(Exception):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class ModelTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)  # input and output tokens, for tracing


async def call_model(messages: list[dict], system: str, tools: list[dict] | None = None):
    settings = get_settings()
    try:
        if settings.llm_provider == "anthropic":
            return await _call_anthropic(messages, system, tools)
        return await _call_openai(messages, system, tools)
    except LLMError:
        raise
    except Exception as exc:  # SDK errors become one error type the agent can report
        raise LLMError(f"{type(exc).__name__}: {exc}") from exc


async def _call_anthropic(messages, system, tools) -> ModelTurn:
    import anthropic

    settings = get_settings()
    client = anthropic.AsyncAnthropic(api_key=settings.llm_api_key or None)
    response = await client.messages.create(
        model=settings.llm_model,
        max_tokens=2048,
        system=system,
        messages=messages,
        **({"tools": tools} if tools else {}),
    )
    return ModelTurn(
        text="".join(b.text for b in response.content if b.type == "text"),
        tool_calls=[
            ToolCall(b.id, b.name, b.input) for b in response.content if b.type == "tool_use"
        ],
        usage={"input": response.usage.input_tokens, "output": response.usage.output_tokens},
    )


def _to_openai(messages: list[dict], system: str) -> list[dict]:
    out = [{"role": "system", "content": system}]
    for m in messages:
        if isinstance(m["content"], str):
            out.append({"role": m["role"], "content": m["content"]})
        elif m["role"] == "assistant":
            calls = [b for b in m["content"] if b["type"] == "tool_use"]
            out.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["name"], "arguments": json.dumps(c["input"])},
                        }
                        for c in calls
                    ],
                }
            )
        else:  # tool results: one OpenAI "tool" message each
            for b in m["content"]:
                text = ("ERROR: " if b.get("is_error") else "") + b["content"]
                out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": text})
    return out


async def _call_openai(messages, system, tools) -> ModelTurn:
    import openai

    settings = get_settings()
    client = openai.AsyncOpenAI(
        api_key=settings.llm_api_key or "local", base_url=settings.llm_base_url_resolved or None
    )
    effort = settings.llm_reasoning_effort or ("low" if "gpt-oss" in settings.llm_model else "")
    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in tools or []
    ]

    async def create(msgs, with_tools):
        return await client.chat.completions.create(
            model=settings.llm_model,
            max_tokens=2048,
            messages=msgs,
            **({"reasoning_effort": effort} if effort else {}),
            **({"tools": openai_tools} if with_tools and openai_tools else {}),
        )

    msgs = _to_openai(messages, system)
    try:
        response = await create(msgs, True)
    except openai.BadRequestError as exc:
        # gpt-oss on Groq sometimes "calls" a tool that does not exist to deliver its final answer.
        if "tool_use_failed" not in str(exc):
            raise
        response = await create([*msgs, {"role": "user", "content": FINAL_ANSWER_NUDGE}], False)
    message = response.choices[0].message
    try:
        calls = [
            ToolCall(c.id, c.function.name, json.loads(c.function.arguments))
            for c in message.tool_calls or []
        ]
    except json.JSONDecodeError as exc:
        raise LLMError(f"Model returned malformed tool arguments: {exc}") from exc
    usage = response.usage
    tokens = {"input": usage.prompt_tokens, "output": usage.completion_tokens} if usage else {}
    return ModelTurn(text=message.content or "", tool_calls=calls, usage=tokens)
