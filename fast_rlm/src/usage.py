from dataclasses import dataclass
from typing import Optional

from fast_rlm.src.logging import Usage


@dataclass
class _GlobalUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cost: Optional[float] = None


_global_usage = _GlobalUsage()


def reset_usage() -> None:
    global _global_usage
    _global_usage = _GlobalUsage()


def track_usage(u: Usage) -> None:
    _global_usage.prompt_tokens += u.prompt_tokens
    _global_usage.completion_tokens += u.completion_tokens
    _global_usage.total_tokens += u.total_tokens
    _global_usage.cached_tokens += u.cached_tokens
    _global_usage.reasoning_tokens += u.reasoning_tokens
    if u.cost is not None:
        _global_usage.cost = (_global_usage.cost or 0.0) + u.cost


def get_total_usage() -> Usage:
    return Usage(
        prompt_tokens=_global_usage.prompt_tokens,
        completion_tokens=_global_usage.completion_tokens,
        total_tokens=_global_usage.total_tokens,
        cached_tokens=_global_usage.cached_tokens,
        reasoning_tokens=_global_usage.reasoning_tokens,
        cost=_global_usage.cost,
    )
