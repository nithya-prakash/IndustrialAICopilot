"""The agent's tools as an MCP server over stdio: `python -m app.mcp_server`.

It runs the same run_tool code path as the agent, so an MCP client gets the same validation and
citations. It runs locally with the access of whoever starts it; there is no login.
"""

import asyncio
import json

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from app.db import SessionLocal, create_tables
from app.tools import available_tools, run_tool

server = Server("industrial-copilot")


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(name=t["name"], description=t["description"], inputSchema=t["input_schema"])
        for t in available_tools()
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    async with SessionLocal() as db:
        result = await run_tool(name, arguments or {}, db)
    if result.error:
        raise ValueError(result.error)  # the SDK returns it as an isError result
    payload = {"output": result.output, "citations": result.citations}
    return [types.TextContent(type="text", text=json.dumps(payload, default=str))]


async def main() -> None:
    await create_tables()
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
