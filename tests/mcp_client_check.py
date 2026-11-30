#!/usr/bin/env python3
"""End-to-end MCP test: start `llavrag mcp` over stdio with the official MCP client, list tools, call list_sources,
search and get_passage. usage: mcp_client_check.py LLAVRAG_BIN INDEX "QUESTION" [--no-search]"""
import asyncio
import json
import os
import sys
import time

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def text_of(result):
    out = []
    for c in result.content:
        out.append(getattr(c, "text", str(c)))
    return "\n".join(out)


async def main():
    binary, index, question = sys.argv[1], sys.argv[2], sys.argv[3]
    extra = ["--lazy"] if "--no-search" in sys.argv else []
    params = StdioServerParameters(command=binary, args=["mcp", "--index", index, *extra], env=dict(os.environ))
    t0 = time.time()
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            info = getattr(init, "server_info", None) or getattr(init, "serverInfo")
            print(f"initialize ok in {time.time() - t0:.1f}s: server {info.name}")
            tools = await session.list_tools()
            print("tools:", [t.name for t in tools.tools])
            assert "untrusted" in (getattr(init, "instructions", None) or ""), "server instructions lack the untrusted-data rule"
            assert all("untrusted" in (t.description or "") for t in tools.tools), "a tool description lacks the rule"
            print("untrusted-data rule: in the server instructions and all tool descriptions")
            r = await session.call_tool("list_sources", {})
            print("list_sources:", text_of(r)[:300])
            if "--no-search" in sys.argv:
                return
            t = time.time()
            r = await session.call_tool("search", {"query": question, "top_k": 3})
            body = text_of(r)
            err = getattr(r, "is_error", getattr(r, "isError", None))
            print(f"search ({time.time() - t:.1f}s, incl. model load if first): error={err}")
            print(body[:1200])
            try:
                first = json.loads(body)
                first = first[0] if isinstance(first, list) else (first.get("result") or [first])[0]
                pid = first["passage_id"]
            except Exception:
                sc = getattr(r, "structured_content", None) or getattr(r, "structuredContent", None) or {}
                pid = (sc.get("result") or [{}])[0].get("passage_id")
            if pid is not None:
                r = await session.call_tool("get_passage", {"passage_id": pid})
                print("get_passage:", text_of(r)[:400])


asyncio.run(main())
