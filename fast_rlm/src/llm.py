import os
import re
from typing import Any, Optional

from openai import OpenAI

from fast_rlm.src.logging import Usage
from fast_rlm.src.prompt import build_system_prompt

_DEFAULT_MAX_RETRIES = 3
_DEFAULT_TIMEOUT = 600.0

_api_key = os.environ.get("RLM_MODEL_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
_base_url = os.environ.get("RLM_MODEL_BASE_URL", "https://openrouter.ai/api/v1")


def _make_client(max_retries: int, timeout: float) -> OpenAI:
    if not _api_key:
        raise RuntimeError(
            "RLM_MODEL_API_KEY environment variable is missing or empty.\n"
            "Set it to your API key, e.g.: export RLM_MODEL_API_KEY='sk-...'"
        )
    return OpenAI(api_key=_api_key, base_url=_base_url, max_retries=max_retries, timeout=timeout)


def _extract_usage(completion) -> Usage:
    u = completion.usage
    if not u:
        return Usage()
    details = getattr(u, "prompt_tokens_details", None)
    comp_details = getattr(u, "completion_tokens_details", None)
    cost = getattr(u, "cost", None)
    return Usage(
        prompt_tokens=u.prompt_tokens or 0,
        completion_tokens=u.completion_tokens or 0,
        total_tokens=u.total_tokens or 0,
        cached_tokens=getattr(details, "cached_tokens", 0) or 0,
        reasoning_tokens=getattr(comp_details, "reasoning_tokens", 0) or 0,
        cost=cost,
    )


def generate_code(
    messages: list,
    model_name: str,
    is_leaf: bool = False,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    timeout: float = _DEFAULT_TIMEOUT,
    enable_tools: bool = True,
    enable_structured_io: bool = True,
    enable_compression_guard: bool = True,
    llm_kwargs: Optional[dict] = None,
) -> tuple[str, bool, Any, Usage]:
    client = _make_client(max_retries, timeout)
    system_prompt = build_system_prompt(
        is_leaf,
        enable_tools=enable_tools,
        enable_structured_io=enable_structured_io,
        enable_compression_guard=enable_compression_guard,
    )
    params = {
        "model": model_name,
        "messages": [{"role": "system", "content": system_prompt}, *messages],
        **(llm_kwargs or {}),
    }
    try:
        completion = client.chat.completions.create(**params)
    except Exception as e:
        print(f"✖ API call failed: {e}")
        raise

    message = completion.choices[0].message
    content = message.content or ""
    usage = _extract_usage(completion)

    repl_matches = re.findall(r"```repl([\s\S]*?)```", content)
    code = "\n".join(m.strip() for m in repl_matches)

    if not code:
        return "", False, message, usage
    return code, True, message, usage


def confirm_delegation(
    base_messages: list,
    confirm_question: str,
    model_name: str,
    is_leaf: bool,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    timeout: float = _DEFAULT_TIMEOUT,
    enable_tools: bool = True,
    enable_structured_io: bool = True,
    enable_compression_guard: bool = True,
    llm_kwargs: Optional[dict] = None,
) -> tuple[bool, str, Usage]:
    client = _make_client(max_retries, timeout)
    system_prompt = build_system_prompt(
        is_leaf,
        enable_tools=enable_tools,
        enable_structured_io=enable_structured_io,
        enable_compression_guard=enable_compression_guard,
    )
    params = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            *base_messages,
            {"role": "user", "content": confirm_question},
        ],
        **(llm_kwargs or {}),
    }
    completion = client.chat.completions.create(**params)
    content = (completion.choices[0].message.content or "").strip()
    usage = _extract_usage(completion)

    first_word = re.sub(r"^[^a-zA-Z]+", "", content)[:4].upper()
    approve = not first_word.startswith("NO")
    return approve, content or "(no reason given)", usage
