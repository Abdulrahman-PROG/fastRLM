"""Core recursive agent loop."""

import asyncio
import inspect
import json
import textwrap
from datetime import datetime, timezone
from typing import Any, Optional

import jsonschema

from fast_rlm.src.config import EngineConfig
from fast_rlm.src.llm import confirm_delegation, generate_code
from fast_rlm.src.logging import Logger, Usage
from fast_rlm.src.mcp import McpHandle
from fast_rlm.src.repl import build_namespace, build_probe, inject_mcp_proxies, register_tools
from fast_rlm.src.usage import get_total_usage, track_usage


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _truncate(text: str, limit: int) -> str:
    if len(text) > limit:
        return f"[TRUNCATED: Last {limit} chars shown].. " + text[-limit:]
    if not text:
        return "[EMPTY OUTPUT]"
    return "[FULL OUTPUT SHOWN]... " + text


def _budget_banner(step_index: int, max_calls: int) -> str:
    used = step_index + 1
    if used * 2 < max_calls:
        return ""
    remaining = max_calls - used
    return (
        f"[Steps remaining after this one: {remaining} / {max_calls}]\n"
        f"[You can call a subagent via llm_query(...) to finish smaller tasks if needed. "
        f"Use a divide-and-conquer strategy.]\n"
    )


def _validate_schema(schema: dict, value: Any) -> list[str]:
    try:
        validator = jsonschema.Draft7Validator(schema)
        errors = list(validator.iter_errors(value))
        return [f"  - {e.json_path}: {e.message}" for e in errors]
    except Exception as e:
        return [f"  - (validator error): {e}"]


async def run_subagent(
    context: Any,
    cfg: EngineConfig,
    depth: int = 0,
    parent_run_id: Optional[str] = None,
    output_schema: Optional[dict] = None,
    tool_sources: Optional[list[str]] = None,
    env_vars: Optional[dict[str, str]] = None,
    mcp: Optional[McpHandle] = None,
    mcp_allowed_servers: Optional[list[str]] = None,
    llm_kwargs: Optional[dict] = None,
    confirm_info: Optional[dict] = None,
) -> Any:
    effective_schema = output_schema if cfg.enable_structured_io else None
    effective_context = (
        json.dumps(context)
        if not cfg.enable_structured_io and not isinstance(context, str)
        else context
    )

    logger = Logger(depth, cfg.max_calls_per_subagent, parent_run_id)
    logger.log_agent_start()

    model_name = cfg.primary_agent if depth == 0 else cfg.sub_agent
    is_leaf = depth >= cfg.max_depth
    timeout = cfg.api_timeout_ms / 1000.0

    # ── Build REPL namespace ─────────────────────────────────────────────────
    ns = build_namespace()

    if env_vars:
        import os as _os
        _os.environ.update(env_vars)

    ns["context"] = (
        effective_context
        if isinstance(effective_context, str)
        else json.loads(json.dumps(effective_context))
    )

    # ── MCP setup ────────────────────────────────────────────────────────────
    allowed_servers = (
        mcp_allowed_servers
        if mcp_allowed_servers is not None
        else (list(mcp.server_names) if mcp else [])
    )
    mcp_enabled = mcp is not None and (mcp_allowed_servers is None or len(allowed_servers) > 0)

    mcp_data: dict | None = None
    if mcp_enabled:
        scoped_tools = [t for t in mcp.tools if mcp_allowed_servers is None or t["server"] in allowed_servers]
        scoped_resources = [r for r in mcp.resources if mcp_allowed_servers is None or r["server"] in allowed_servers]
        scoped_templates = [t for t in mcp.resource_templates if mcp_allowed_servers is None or t["server"] in allowed_servers]
        mcp_data = {
            "allowedServers": None if mcp_allowed_servers is None else allowed_servers,
            "tools": [{"server": t["server"], "name": t["name"], "description": t["description"]} for t in scoped_tools],
            "schemas": {f"{t['server']}.{t['name']}": t["inputSchema"] for t in scoped_tools},
            "resources": scoped_resources,
            "resourceTemplates": scoped_templates,
        }
        inject_mcp_proxies(ns, mcp, mcp_data)

    # ── Register tools ────────────────────────────────────────────────────────
    if cfg.enable_tools and tool_sources:
        register_tools(ns, tool_sources)

    # ── Wire llm_query and batch_llm_query ───────────────────────────────────
    async def _llm_query_impl(
        child_context: Any,
        child_schema=None,
        child_tools=None,
        child_mcp=None,
        suppress_guard: bool = False,
    ) -> Any:
        if depth >= cfg.max_depth:
            raise RuntimeError(
                "MAXIMUM DEPTH REACHED. You must solve this task on your own without calling llm_query."
            )
        if not isinstance(child_context, (str, dict, list)):
            raise TypeError(f"llm_query expects a string or dict/list context, got {type(child_context).__name__}")

        child_schema_dict = None
        if child_schema is not None and cfg.enable_structured_io:
            if not isinstance(child_schema, dict):
                raise TypeError(f"llm_query output_schema must be a JSON Schema dict, got {type(child_schema).__name__}")
            child_schema_dict = child_schema

        child_tool_sources = None
        if child_tools is not None and cfg.enable_tools:
            srcs = []
            for t in child_tools:
                stashed = getattr(t, "__fast_rlm_source__", None)
                srcs.append(stashed if stashed is not None else textwrap.dedent(inspect.getsource(t)))
            child_tool_sources = srcs

        child_mcp_list: list[str] = []
        if child_mcp is not None:
            if not isinstance(child_mcp, list) or not all(isinstance(x, str) for x in child_mcp):
                raise TypeError("llm_query mcp must be a list of server-name strings")
            child_mcp_list = child_mcp

        print("↳ llm_query called")

        _confirm_info = None
        if cfg.enable_compression_guard and not suppress_guard:
            size_of = lambda v: len(v) if isinstance(v, str) else len(json.dumps(v))
            parent_chars = size_of(effective_context)
            child_chars = size_of(child_context)
            if parent_chars >= cfg.compression_min_chars and child_chars >= cfg.compression_ratio * parent_chars:
                _confirm_info = {"childChars": child_chars, "parentChars": parent_chars}

        return await run_subagent(
            child_context, cfg,
            depth=depth + 1,
            parent_run_id=logger.run_id,
            output_schema=child_schema_dict,
            tool_sources=child_tool_sources,
            env_vars=env_vars,
            mcp=mcp,
            mcp_allowed_servers=child_mcp_list,
            llm_kwargs=llm_kwargs,
            confirm_info=_confirm_info,
        )

    class _LazyQuery:
        __slots__ = ("context", "schema", "tools", "mcp_servers")

        def __init__(self, ctx, schema, tools, mcp_servers):
            self.context = ctx
            self.schema = schema
            self.tools = tools
            self.mcp_servers = mcp_servers

        def __await__(self):
            return self._run(False).__await__()

        async def _run(self, suppress: bool):
            return await _llm_query_impl(self.context, self.schema, self.tools, self.mcp_servers, suppress)

    def llm_query(ctx, schema=None, *, tools=None, mcp=None):
        return _LazyQuery(ctx, schema, tools, mcp)

    async def batch_llm_query(*queries):
        qs = list(queries)
        if len(qs) == 1 and isinstance(qs[0], (list, tuple)):
            qs = list(qs[0])
        if not all(isinstance(q, _LazyQuery) for q in qs):
            raise TypeError("batch_llm_query expects llm_query(...) calls")

        if cfg.enable_compression_guard:
            parent_str = effective_context if isinstance(effective_context, str) else json.dumps(effective_context)
            parent_chars = len(parent_str)
            items = [
                {"childChars": len(q.context if isinstance(q.context, str) else json.dumps(q.context))}
                for q in qs
            ]
            any_large = any(
                parent_chars >= cfg.compression_min_chars and
                it["childChars"] >= cfg.compression_ratio * parent_chars
                for it in items
            )
            if any_large:
                confirm_q = (
                    f"BATCH DELEGATION CHECK: You are about to fan out {len(qs)} parallel sub-agent calls.\n"
                    f"Parent context: {parent_chars:,} chars. "
                    f"Largest child: {max(it['childChars'] for it in items):,} chars.\n"
                    f"Reply YES if this is a genuine map step, or NO if the parent should compress first."
                )
                approve, reason, u = confirm_delegation(
                    ns.get("__messages__", []), confirm_q, model_name, is_leaf,
                    max_retries=cfg.api_max_retries, timeout=timeout,
                    enable_tools=cfg.enable_tools,
                    enable_structured_io=cfg.enable_structured_io,
                    enable_compression_guard=cfg.enable_compression_guard,
                    llm_kwargs=llm_kwargs,
                )
                track_usage(u)
                if not approve:
                    raise RuntimeError(
                        "BATCH_DELEGATION_REJECTED: this parallel batch was declined as under-compressed. "
                        "Slice/filter/summarize each context in your OWN REPL first."
                    )

        return await asyncio.gather(*[q._run(True) for q in qs])

    ns["llm_query"] = llm_query
    ns["batch_llm_query"] = batch_llm_query

    if cfg.enable_compression_guard:
        _real_gather = asyncio.gather

        def _guarded_gather(*aws, **kw):
            if any(isinstance(a, _LazyQuery) for a in aws):
                raise RuntimeError(
                    "Do not call llm_query inside asyncio.gather. Use batch_llm_query(...) instead."
                )
            return _real_gather(*aws, **kw)

        ns["asyncio"] = type("asyncio_proxy", (), {
            "gather": staticmethod(_guarded_gather),
            **{k: v for k, v in vars(asyncio).items() if k != "gather"},
        })()
    else:
        import asyncio as _asyncio_mod
        ns["asyncio"] = _asyncio_mod

    # ── Initial probe ─────────────────────────────────────────────────────────
    stdout_buf: list[str] = []

    def _capture_print(*args, **kwargs):
        end = kwargs.get("end", "\n")
        sep = kwargs.get("sep", " ")
        stdout_buf.append(sep.join(str(a) for a in args) + end)

    ns["print"] = _capture_print

    probe_output = build_probe(
        ns, effective_schema, cfg.enable_tools,
        mcp_enabled=mcp_enabled,
        mcp_data=mcp_data,
        allowed_servers=allowed_servers if mcp_enabled else None,
    )

    messages: list[dict] = [
        {
            "role": "user",
            "content": (
                f"Outputs will always be truncated to last {cfg.truncate_len} characters.\n"
                f"code:\n```repl\n# initial probe\n```\n\nOutput:\n{probe_output}"
            ),
        }
    ]
    ns["__messages__"] = messages

    logger.log_step(0, "# initial probe", Usage(), output=probe_output, has_error=False)

    # ── Compression guard self-confirm ────────────────────────────────────────
    if confirm_info and cfg.enable_compression_guard:
        child_chars = confirm_info["childChars"]
        parent_chars = confirm_info["parentChars"]
        pct = round(child_chars / max(1, parent_chars) * 100)
        confirm_q = (
            f"STOP — confirmation required before this delegation runs.\n"
            f"You were handed a context of {child_chars:,} characters via the parent's llm_query call — "
            f"that is {pct}% of the delegating agent's own context ({parent_chars:,} chars).\n"
            f"Reply on the FIRST line with exactly YES (appropriate delegation) or NO (compress first).\n"
            f"If NO: give a one-line reason, then a ```repl code block the caller can run to compress."
        )
        print("Confirming delegation...")
        approve, reason, u = confirm_delegation(
            messages, confirm_q, model_name, is_leaf,
            max_retries=cfg.api_max_retries, timeout=timeout,
            enable_tools=cfg.enable_tools,
            enable_structured_io=cfg.enable_structured_io,
            enable_compression_guard=cfg.enable_compression_guard,
            llm_kwargs=llm_kwargs,
        )
        track_usage(u)
        if not approve:
            logger.log_agent_end()
            raise RuntimeError(
                f"DELEGATION_REJECTED: this call was declined as under-compressed ({pct}% of your context). "
                f"Compress in YOUR OWN REPL first.\nSuggested code:\n{reason}"
            )
        print("✔ Delegation approved")

    # ── Main agent loop ───────────────────────────────────────────────────────
    for i in range(cfg.max_calls_per_subagent):
        llm_start = _now()
        print("Generating code...")
        code, success, message, usage = generate_code(
            messages, model_name, is_leaf,
            max_retries=cfg.api_max_retries,
            timeout=timeout,
            enable_tools=cfg.enable_tools,
            enable_structured_io=cfg.enable_structured_io,
            enable_compression_guard=cfg.enable_compression_guard,
            llm_kwargs=llm_kwargs,
        )
        llm_end = _now()

        messages.append({"role": "assistant", "content": message.content or ""})
        track_usage(usage)
        total = get_total_usage()

        if total.cost is not None and total.cost > cfg.max_money_spent:
            raise RuntimeError(f"Budget exceeded: ${total.cost:.4f} spent, limit is ${cfg.max_money_spent}")
        if total.completion_tokens > cfg.max_completion_tokens:
            raise RuntimeError(f"Completion token budget exceeded: {total.completion_tokens:,}, limit is {cfg.max_completion_tokens:,}")
        if total.prompt_tokens > cfg.max_prompt_tokens:
            raise RuntimeError(f"Prompt token budget exceeded: {total.prompt_tokens:,}, limit is {cfg.max_prompt_tokens:,}")

        print("✔ Code generated")

        if not success:
            logger.log_step(i + 1, code or "", usage, timestamps={"llm_call_start": llm_start, "llm_call_end": llm_end})
            messages.append({
                "role": "user",
                "content": f"{_budget_banner(i, cfg.max_calls_per_subagent)}Error: We could not extract code because you may not have used repl block!",
            })
            continue

        # ── Execute code ──────────────────────────────────────────────────────
        stdout_buf.clear()
        ns["print"] = _capture_print
        exec_start = _now()
        exec_error: Optional[str] = None
        try:
            if "await " in code or "async " in code:
                _wrapped = "async def __agent_step__():\n" + textwrap.indent(code, "    ")
                exec(_wrapped, ns)
                asyncio.get_event_loop().run_until_complete(ns["__agent_step__"]())
            else:
                exec(code, ns)
        except Exception as e:
            exec_error = f"\nError: {e} "
        exec_end = _now()

        output_text = "".join(stdout_buf) + (exec_error or "")
        truncated = _truncate(output_text, cfg.truncate_len)
        timestamps = {
            "llm_call_start": llm_start, "llm_call_end": llm_end,
            "execution_start": exec_start, "execution_end": exec_end,
        }

        # ── Check FINAL ───────────────────────────────────────────────────────
        if ns.get("__final_result_set__"):
            result = ns["__final_result__"]

            if effective_schema:
                errors = _validate_schema(effective_schema, result)
                if errors:
                    schema_str = json.dumps(effective_schema, indent=2)
                    feedback = (
                        f"FINAL value failed schema validation.\n\n"
                        f"Required JSON Schema:\n{schema_str}\n\n"
                        f"Validation errors:\n" + "\n".join(errors) + "\n\n"
                        f"Fix the value and call FINAL again. The agent state is preserved."
                    )
                    ns["__final_result__"] = None
                    ns["__final_result_set__"] = False
                    output_text += f"\n{feedback}\n"
                    truncated_err = _truncate(output_text, cfg.truncate_len)
                    logger.log_step(i + 1, code, usage, output=truncated_err, has_error=True, timestamps=timestamps)
                    messages.append({"role": "user", "content": f"{_budget_banner(i, cfg.max_calls_per_subagent)}Output: \n{truncated_err}"})
                    continue

            logger.log_step(i + 1, code, usage, timestamps=timestamps)
            logger.log_final_result(result)
            logger.log_agent_end()
            return result

        has_error = "Error" in output_text
        logger.log_step(i + 1, code, usage, output=truncated, has_error=has_error, timestamps=timestamps)
        messages.append({"role": "user", "content": f"{_budget_banner(i, cfg.max_calls_per_subagent)}Output: \n{truncated}"})

    logger.log_agent_end()
    raise RuntimeError("Did not finish the function stack before subagent died")
