import inspect
import os
import textwrap
from dataclasses import dataclass, fields
from typing import Any, Callable, Optional

from fast_rlm.src.config import EngineConfig
from fast_rlm.src.engine import run_engine


_PRIMITIVE_JSON_SCHEMAS = {
    str: {"type": "string"},
    int: {"type": "integer"},
    float: {"type": "number"},
    bool: {"type": "boolean"},
    list: {"type": "array"},
    dict: {"type": "object"},
}


def _to_json_schema(schema: Any) -> dict:
    if isinstance(schema, dict):
        return schema
    if isinstance(schema, type) and schema in _PRIMITIVE_JSON_SCHEMAS:
        return _PRIMITIVE_JSON_SCHEMAS[schema]
    try:
        from pydantic import BaseModel, TypeAdapter
    except ImportError as e:
        raise TypeError(
            "output_schema must be a JSON Schema dict, a primitive type "
            "(str/int/float/bool/list/dict), or a pydantic type. "
            "Install pydantic to use Pydantic models or generic types."
        ) from e
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return schema.model_json_schema()
    return TypeAdapter(schema).json_schema()


def _extract_tool_source(tool: Callable) -> str:
    if not callable(tool):
        raise TypeError(f"tools must be callables, got {type(tool).__name__}")
    try:
        src = inspect.getsource(tool)
    except (OSError, TypeError) as e:
        raise TypeError(
            f"Could not extract source for tool {getattr(tool, '__name__', tool)!r}. "
            f"Tools must be regular Python functions defined in a source file "
            f"(not lambdas, builtins, or REPL-defined). ({e})"
        ) from e
    return textwrap.dedent(src)


@dataclass
class RLMConfig:
    """Configuration for fast-rlm."""

    primary_agent: str = "z-ai/glm-5"
    sub_agent: str = "minimax/minimax-m2.5"
    max_depth: int = 3
    max_calls_per_subagent: int = 20
    truncate_len: int = 2000
    max_money_spent: float = 0.2
    max_completion_tokens: int = 50000
    max_prompt_tokens: int = 200000
    api_max_retries: int = 3
    api_timeout_ms: int = 600000
    enable_tools: bool = True
    enable_structured_io: bool = True
    enable_compression_guard: bool = True
    compression_min_chars: int = 5000
    compression_ratio: float = 0.6

    def _to_engine_config(self) -> EngineConfig:
        return EngineConfig(
            primary_agent=self.primary_agent,
            sub_agent=self.sub_agent,
            max_depth=self.max_depth,
            max_calls_per_subagent=self.max_calls_per_subagent,
            truncate_len=self.truncate_len,
            max_money_spent=self.max_money_spent,
            max_completion_tokens=self.max_completion_tokens,
            max_prompt_tokens=self.max_prompt_tokens,
            api_max_retries=self.api_max_retries,
            api_timeout_ms=self.api_timeout_ms,
            enable_tools=self.enable_tools,
            enable_structured_io=self.enable_structured_io,
            enable_compression_guard=self.enable_compression_guard,
            compression_min_chars=self.compression_min_chars,
            compression_ratio=self.compression_ratio,
        )


def run(
    query: "str | dict",
    prefix: Optional[str] = None,
    config: Optional["RLMConfig | dict"] = None,
    verbose: bool = True,
    output_schema: Optional[Any] = None,
    tools: Optional[list[Callable]] = None,
    env_variables: Optional[dict[str, str]] = None,
    mcp_servers: Optional[dict[str, dict]] = None,
    llm_kwargs: Optional[dict] = None,
    vertex: bool = False,
) -> dict:
    """Run a fast-rlm query.

    Args:
        query: The question / context to process. Either a string or a JSON-
            serializable dict — when a dict, the agent receives `context` as a
            real Python dict and the initial probe prints its top-level schema.
        prefix: Optional log filename prefix.
        config: RLMConfig object or dict of overrides (e.g. primary_agent, max_depth).
        verbose: Kept for API compatibility; output always goes to stdout.
        output_schema: Optional schema the root agent's FINAL value must satisfy.
            Accepts a Pydantic model class, a primitive Python type (str/int/
            float/bool/list/dict), a pydantic.TypeAdapter-compatible type, or
            a raw JSON Schema dict.
        tools: Optional list of Python callables exposed to the root agent.
        env_variables: Optional dict of string KV pairs injected as os.environ
            entries before each agent step.
        mcp_servers: Optional dict of MCP servers to connect. Each value is a
            stdio config {"command", "args", "env"} or HTTP config {"url", "headers"}.
            Requires: pip install mcp
        llm_kwargs: Optional dict of extra parameters for every LLM call
            (e.g. {"temperature": 0.1, "seed": 7}).
        vertex: Kept for API compatibility; Vertex AI not supported in pure-Python mode.

    Returns:
        Dict with 'results', 'usage', and optionally 'log_file'.
    """
    if vertex:
        raise NotImplementedError(
            "Vertex AI is not supported in the pure-Python engine. "
            "Set RLM_MODEL_BASE_URL to a Vertex-compatible OpenAI endpoint instead."
        )

    if not isinstance(query, (str, dict)):
        raise TypeError(f"query must be a str or dict, got {type(query).__name__}")

    if env_variables is not None:
        if not isinstance(env_variables, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in env_variables.items()
        ):
            raise TypeError("env_variables must be a dict[str, str]")

    if mcp_servers is not None:
        if not isinstance(mcp_servers, dict) or not all(
            isinstance(k, str) and isinstance(v, dict) for k, v in mcp_servers.items()
        ):
            raise TypeError("mcp_servers must be a dict[str, dict]")

    if llm_kwargs is not None:
        if not isinstance(llm_kwargs, dict) or not all(isinstance(k, str) for k in llm_kwargs):
            raise TypeError("llm_kwargs must be a dict with string keys")

    # Resolve config
    rlm_cfg = RLMConfig()
    if config is not None:
        overrides = config if isinstance(config, dict) else {
            f.name: getattr(config, f.name) for f in fields(config)
        }
        valid_fields = {f.name for f in fields(RLMConfig)}
        for k, v in overrides.items():
            if k in valid_fields:
                setattr(rlm_cfg, k, v)

    engine_cfg = rlm_cfg._to_engine_config()

    tool_sources = [_extract_tool_source(t) for t in tools] if tools else None
    schema_dict = _to_json_schema(output_schema) if output_schema is not None else None
    log_dir = os.path.join(os.getcwd(), "logs")

    data = run_engine(
        query,
        engine_cfg,
        prefix=prefix,
        log_dir=log_dir,
        output_schema=schema_dict,
        tool_sources=tool_sources,
        env_vars=env_variables,
        mcp_configs=mcp_servers,
        llm_kwargs=llm_kwargs,
    )

    if "error" in data:
        raise RuntimeError(f"fast-rlm engine failed: {data['error']}")

    return data
