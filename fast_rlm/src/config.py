from dataclasses import dataclass


@dataclass
class EngineConfig:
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
