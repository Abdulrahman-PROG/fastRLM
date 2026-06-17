"""Public entry point for the pure-Python RLM engine."""

import asyncio
from typing import Any, Optional

from fast_rlm.src.agent import run_subagent
from fast_rlm.src.config import EngineConfig
from fast_rlm.src.logging import flush_log, get_log_file, print_global_usage
from fast_rlm.src.mcp import connect_mcp_servers
from fast_rlm.src.usage import get_total_usage, reset_usage


def run_engine(
    query: Any,
    cfg: EngineConfig,
    prefix: Optional[str] = None,
    log_dir: str = "./logs",
    output_schema: Optional[dict] = None,
    tool_sources: Optional[list[str]] = None,
    env_vars: Optional[dict[str, str]] = None,
    mcp_configs: Optional[dict] = None,
    llm_kwargs: Optional[dict] = None,
) -> dict:
    """Run a fast-rlm query and return results, usage, and log file path."""
    from fast_rlm.src.logging import set_log_dir, set_log_prefix

    if prefix:
        set_log_prefix(prefix)
    set_log_dir(log_dir)
    reset_usage()

    async def _run():
        mcp = None
        try:
            if mcp_configs:
                mcp = await connect_mcp_servers(mcp_configs)
                print(
                    f"✔ MCP connected: {len(mcp.tools)} tool(s), "
                    f"{len(mcp.resources)} resource(s) across [{', '.join(mcp.server_names)}]"
                )

            result = await run_subagent(
                query, cfg,
                output_schema=output_schema,
                tool_sources=tool_sources,
                env_vars=env_vars,
                mcp=mcp,
                mcp_allowed_servers=None,
                llm_kwargs=llm_kwargs,
            )
            print_global_usage(get_total_usage())
            return result, None
        except Exception as e:
            return None, str(e)
        finally:
            if mcp:
                try:
                    await mcp.close_all()
                except Exception:
                    pass
            flush_log()
            log_file = get_log_file()
            if log_file:
                print(f"\n📝 Log saved to: {log_file}")
                print(f"   View with: fast-rlm-log {log_file} --stats")

    result, error = asyncio.run(_run())
    total = get_total_usage()

    out: dict = {
        "results": result,
        "log_file": get_log_file(),
        "usage": {
            "prompt_tokens": total.prompt_tokens,
            "completion_tokens": total.completion_tokens,
            "total_tokens": total.total_tokens,
            "cached_tokens": total.cached_tokens,
            "reasoning_tokens": total.reasoning_tokens,
            "cost": total.cost,
        },
    }
    if error:
        out["error"] = error
    return out
