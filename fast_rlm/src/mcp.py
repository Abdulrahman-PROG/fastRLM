"""MCP (Model Context Protocol) client manager."""

import json
from typing import Any


class McpHandle:
    def __init__(self):
        self.tools: list[dict] = []
        self.resources: list[dict] = []
        self.resource_templates: list[dict] = []
        self.server_names: list[str] = []
        self._clients: dict = {}

    async def call_tool(self, server: str, tool: str, args: dict) -> str:
        raise NotImplementedError

    async def read_resource(self, server: str, uri: str) -> str:
        raise NotImplementedError

    async def close_all(self) -> None:
        pass


async def connect_mcp_servers(configs: dict) -> McpHandle:
    """Connect to one or more MCP servers and return a unified handle.

    Each config value is either:
      - stdio: {"command": str, "args": [...], "env": {...}}
      - HTTP:  {"url": str, "headers": {...}}

    Requires: pip install mcp
    """
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from mcp.client.sse import sse_client
    except ImportError:
        raise RuntimeError(
            "MCP support requires 'mcp' package. Install with: pip install mcp"
        )

    handle = McpHandle()

    for name, cfg in configs.items():
        if "url" in cfg:
            ctx = sse_client(cfg["url"], headers=cfg.get("headers", {}))
        else:
            params = StdioServerParameters(
                command=cfg["command"],
                args=cfg.get("args", []),
                env=cfg.get("env"),
            )
            ctx = stdio_client(params)

        read, write = await ctx.__aenter__()
        session = ClientSession(read, write)
        await session.__aenter__()
        await session.initialize()

        handle._clients[name] = (session, ctx)
        handle.server_names.append(name)

        try:
            listed = await session.list_tools()
            for t in listed.tools:
                handle.tools.append({
                    "server": name, "name": t.name,
                    "description": t.description or "",
                    "inputSchema": t.inputSchema or {"type": "object"},
                })
        except Exception:
            pass

        try:
            listed = await session.list_resources()
            for r in listed.resources:
                handle.resources.append({
                    "server": name, "uri": r.uri,
                    "name": r.name or r.uri,
                    "description": getattr(r, "description", None),
                })
        except Exception:
            pass

        try:
            listed = await session.list_resource_templates()
            for t in listed.resource_templates:
                handle.resource_templates.append({
                    "server": name, "uriTemplate": t.uriTemplate,
                    "name": t.name or t.uriTemplate,
                    "description": getattr(t, "description", None),
                })
        except Exception:
            pass

    async def _call_tool(server: str, tool: str, args: dict) -> str:
        session, _ = handle._clients[server]
        result = await session.call_tool(tool, args)
        return json.dumps({
            "content": [{"type": "text", "text": c.text} for c in result.content if hasattr(c, "text")],
            "isError": result.isError,
        })

    async def _read_resource(server: str, uri: str) -> str:
        session, _ = handle._clients[server]
        result = await session.read_resource(uri)
        return json.dumps({"contents": [{"text": c.text} for c in result.contents if hasattr(c, "text")]})

    async def _close_all() -> None:
        for session, ctx in handle._clients.values():
            try:
                await session.__aexit__(None, None, None)
                await ctx.__aexit__(None, None, None)
            except Exception:
                pass

    handle.call_tool = _call_tool
    handle.read_resource = _read_resource
    handle.close_all = _close_all
    return handle
