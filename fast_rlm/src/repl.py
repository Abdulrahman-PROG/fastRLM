"""REPL namespace bootstrap.

The string _REPL_SETUP is exec()'d into the agent's shared namespace before
each run. It installs FINAL(), a patched print() that pretty-prints Pydantic
models and dicts, and __register_tool__() for loading user-supplied tool sources.
"""

import inspect
import json
from typing import Any


_REPL_SETUP = '''
import builtins as __builtins__
import json as __json__

__final_result__ = None
__final_result_set__ = False
__tools__ = []

def FINAL(x):
    global __final_result__, __final_result_set__
    __final_result__ = x
    __final_result_set__ = True

__real_print__ = __builtins__.print

def __coerce_for_print__(o, _seen=None):
    if _seen is None:
        _seen = set()
    _oid = id(o)
    if _oid in _seen:
        return o
    try:
        from pydantic import BaseModel as __BM
        if isinstance(o, __BM):
            return o.model_dump(mode="json")
    except ImportError:
        pass
    if isinstance(o, dict):
        _seen.add(_oid)
        return {k: __coerce_for_print__(v, _seen) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        _seen.add(_oid)
        return [__coerce_for_print__(x, _seen) for x in o]
    return o

def print(*args, **kwargs):
    _out = []
    for _a in args:
        _c = __coerce_for_print__(_a)
        if _c is _a or isinstance(_a, (str, bytes, int, float, bool)) or _a is None:
            _out.append(_a)
            continue
        try:
            _out.append(__json__.dumps(_c, indent=2, default=str, ensure_ascii=False))
        except Exception:
            _out.append(_a)
    __real_print__(*_out, **kwargs)

__builtins__.print = print

def __register_tool__(src):
    _ns = {}
    exec(src, globals(), _ns)
    _fn = next((v for v in _ns.values() if callable(v)), None)
    if _fn is None:
        raise ValueError("Tool source defined no callable: " + src[:200])
    try:
        _fn.__fast_rlm_source__ = src
    except (AttributeError, TypeError):
        pass
    globals()[_fn.__name__] = _fn
    __tools__.append(_fn)
'''


def build_namespace() -> dict[str, Any]:
    """Create a fresh REPL namespace with FINAL, print, and __register_tool__."""
    ns: dict[str, Any] = {}
    exec(_REPL_SETUP, ns)
    return ns


def build_probe(
    ns: dict,
    effective_schema: dict | None,
    enable_tools: bool,
    mcp_enabled: bool = False,
    mcp_data: dict | None = None,
    allowed_servers: list | None = None,
) -> str:
    """Build the initial context probe string shown to the agent."""
    lines: list[str] = []

    if effective_schema:
        lines.append("Required output schema for FINAL (JSON Schema):")
        lines.append(json.dumps(effective_schema, indent=2))
        lines.append("---")

    ctx = ns["context"]
    if isinstance(ctx, dict):
        lines.append("Context type: dict")
        lines.append(f"Keys ({len(ctx)}): {list(ctx.keys())}")
        lines.append("---")
        for k, v in ctx.items():
            type_name = type(v).__name__
            try:
                len_info = f", len={len(v)}"
            except TypeError:
                len_info = ""
            preview = str(v)
            if len(preview) > 200:
                preview = preview[:200] + "...[truncated]"
            lines.append(f"  [{k!r}] ({type_name}{len_info}): {preview}")
    else:
        lines.append(f"Context type: {type(ctx).__name__}")
        ctx_str = str(ctx)
        lines.append(f"Context length: {len(ctx_str)}")
        if len(ctx_str) > 500:
            lines.append(f"First 500 characters of str(context): {ctx_str[:500]}")
            lines.append("---")
            lines.append(f"Last 500 characters of str(context): {ctx_str[-500:]}")
        else:
            lines.append(f"Context: {ctx_str}")

    if enable_tools and ns.get("__tools__"):
        tools_list = ns["__tools__"]
        lines.append("---")
        lines.append(f"Available tools ({len(tools_list)}) — callable directly in this REPL.")
        lines.append("NOTE: tools marked [async] must be called with 'await'. Tools marked [sync] are called directly.")
        lines.append("")
        for t in tools_list:
            try:
                sig = str(inspect.signature(t))
            except (TypeError, ValueError):
                sig = "(...)"
            doc = inspect.getdoc(t) or ""
            is_async = inspect.iscoroutinefunction(t)
            kw = "async def" if is_async else "def"
            kind = "[async — needs await]" if is_async else "[sync]"
            lines.append(f"{kw} {t.__name__}{sig}:  {kind}")
            if doc:
                for dl in doc.splitlines():
                    lines.append(f"    {dl}")
            lines.append("")
    else:
        lines.append("---")
        lines.append("Available tools: (none provided)")

    if mcp_enabled and mcp_data and allowed_servers is not None:
        scoped_tools = mcp_data.get("tools", [])
        scoped_resources = mcp_data.get("resources", [])
        scoped_templates = mcp_data.get("resourceTemplates", [])
        lines.append("---")
        lines.append(
            f"MCP: {len(scoped_tools)} tool(s); {len(scoped_resources)} listed resource(s); "
            f"{len(scoped_templates)} resource template(s). Server(s): {allowed_servers}"
        )
        lines.append("  Tools:     mcp_list_tools(server=None) -> names; mcp_tool_schema('server.tool') -> schema; await mcp_call('server','tool',**kwargs)")
        lines.append("  Resources: mcp_list_resources(); await mcp_read_resource(uri, server=None)")
        if scoped_templates:
            lines.append("  Resource templates (fill {placeholders}, then mcp_read_resource(uri, server=...)):")
            for t in scoped_templates:
                lines.append(f"    [{t['server']}] {t['uriTemplate']}  -  {t.get('description', '')}")

    return "\n".join(lines)


def register_tools(ns: dict, tool_sources: list[str]) -> None:
    """Load each tool source string into the namespace."""
    for src in tool_sources:
        exec_ns: dict = {}
        exec(src, ns, exec_ns)
        fn = next((v for v in exec_ns.values() if callable(v)), None)
        if fn:
            try:
                fn.__fast_rlm_source__ = src
            except (AttributeError, TypeError):
                pass
            ns[fn.__name__] = fn
            ns["__tools__"].append(fn)


def inject_mcp_proxies(ns: dict, mcp_handle: Any, mcp_data: dict) -> None:
    """Inject mcp_call, mcp_list_tools etc. into the agent namespace."""
    import json as _json

    ns["__mcp_data__"] = mcp_data
    ns["__mcp_allowed_servers__"] = mcp_data["allowedServers"]

    def _mcp_check(server):
        allowed = ns["__mcp_allowed_servers__"]
        if allowed is not None and server not in allowed:
            raise PermissionError(f"MCP server {server!r} is not available. Available: {allowed}")

    def mcp_list_tools(server=None):
        return [t for t in ns["__mcp_data__"]["tools"] if server is None or t["server"] == server]

    def mcp_tool_schema(name):
        schemas = ns["__mcp_data__"]["schemas"]
        if name in schemas:
            return schemas[name]
        matches = [k for k in schemas if k.split(".", 1)[-1] == name]
        if len(matches) == 1:
            return schemas[matches[0]]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous tool name {name!r}; use 'server.tool'. Matches: {matches}")
        raise KeyError(f"No such MCP tool: {name!r}")

    async def mcp_call(server, tool, **kwargs):
        _mcp_check(server)
        raw = await mcp_handle.call_tool(server, tool, kwargs)
        res = _json.loads(raw)
        if res.get("isError"):
            txt = " ".join(c.get("text", "") for c in res.get("content", []) if isinstance(c, dict))
            raise RuntimeError(f"MCP tool {server}.{tool} failed: {txt}")
        if res.get("structuredContent") is not None:
            return res["structuredContent"]
        texts = [c.get("text", "") for c in res.get("content", []) if isinstance(c, dict) and c.get("type") == "text"]
        return texts[0] if len(texts) == 1 else "\n".join(texts) if texts else res.get("content")

    def mcp_list_resources(server=None):
        return [r for r in ns["__mcp_data__"]["resources"] if server is None or r["server"] == server]

    def mcp_list_resource_templates(server=None):
        return [t for t in ns["__mcp_data__"]["resourceTemplates"] if server is None or t["server"] == server]

    async def mcp_read_resource(uri, server=None):
        if server is None:
            cands = sorted({r["server"] for r in ns["__mcp_data__"]["resources"] if r["uri"] == uri})
            if len(cands) == 1:
                server = cands[0]
            elif ns["__mcp_allowed_servers__"] and len(ns["__mcp_allowed_servers__"]) == 1:
                server = ns["__mcp_allowed_servers__"][0]
            else:
                raise ValueError(f"Cannot infer server for resource {uri!r}; pass server=...")
        _mcp_check(server)
        raw = await mcp_handle.read_resource(server, uri)
        res = _json.loads(raw)
        out = [c.get("text") if c.get("text") is not None else c for c in res.get("contents", []) if isinstance(c, dict)]
        return out[0] if len(out) == 1 else out

    ns["mcp_list_tools"] = mcp_list_tools
    ns["mcp_tool_schema"] = mcp_tool_schema
    ns["mcp_call"] = mcp_call
    ns["mcp_list_resources"] = mcp_list_resources
    ns["mcp_list_resource_templates"] = mcp_list_resource_templates
    ns["mcp_read_resource"] = mcp_read_resource
