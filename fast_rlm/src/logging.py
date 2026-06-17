import json
import logging
import os
import random
import string
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cost: Optional[float] = None


_log_file: Optional[str] = None
_log_prefix: Optional[str] = None
_log_dir: str = "./logs"
_file_handle = None


def set_log_prefix(prefix: str) -> None:
    global _log_prefix
    _log_prefix = prefix


def set_log_dir(directory: str) -> None:
    global _log_dir
    _log_dir = directory


def get_log_file() -> Optional[str]:
    return _log_file


def _init_log() -> None:
    global _log_file, _file_handle
    if _log_file is not None:
        return
    os.makedirs(_log_dir, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat().replace(":", "-").replace(".", "-")
    prefix = f"{_log_prefix}_" if _log_prefix else "run_"
    _log_file = os.path.join(_log_dir, f"{prefix}{ts}.jsonl")
    _file_handle = open(_log_file, "a", buffering=1, encoding="utf-8")
    print(f"📝 Logging to: {_log_file}\n")


def _write_entry(entry: dict) -> None:
    _init_log()
    if _file_handle:
        _file_handle.write(json.dumps(entry, default=str) + "\n")


def flush_log() -> None:
    if _file_handle:
        _file_handle.flush()


def _run_id() -> str:
    ts = int(time.time() * 1000)
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=9))
    return f"{ts}-{suffix}"


class Logger:
    def __init__(self, depth: int, max_steps: int, parent_run_id: Optional[str] = None):
        self.run_id = _run_id()
        self.parent_run_id = parent_run_id
        self.depth = depth
        self.max_steps = max_steps

    def _base(self) -> dict:
        d = {"run_id": self.run_id, "depth": self.depth}
        if self.parent_run_id:
            d["parent_run_id"] = self.parent_run_id
        return d

    def log_agent_start(self) -> None:
        _write_entry({**self._base(), "event_type": "agent_start"})

    def log_agent_end(self) -> None:
        _write_entry({**self._base(), "event_type": "agent_end"})

    def log_step(
        self,
        step: int,
        code: str,
        usage: Usage,
        output: Optional[str] = None,
        has_error: bool = False,
        reasoning: Optional[str] = None,
        timestamps: Optional[dict] = None,
    ) -> None:
        entry = {
            **self._base(),
            "step": step,
            "event_type": "execution_result" if output is not None else "code_generated",
            "code": code,
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
                "cached_tokens": usage.cached_tokens,
                "reasoning_tokens": usage.reasoning_tokens,
                "cost": usage.cost,
            },
        }
        if output is not None:
            entry["output"] = output
            entry["hasError"] = has_error
        if reasoning:
            entry["reasoning"] = reasoning
        if timestamps:
            entry["timestamps"] = timestamps
        _write_entry(entry)
        _print_step(self.depth, step, self.max_steps, code, output, has_error, usage)

    def log_final_result(self, result: Any) -> None:
        _write_entry({**self._base(), "event_type": "final_result", "result": result})
        _print_final_result(result, self.depth)


# ── Terminal UI ──────────────────────────────────────────────────────────────

def _term_width() -> int:
    try:
        return os.get_terminal_size().columns
    except Exception:
        return 80


def _indent(text: str, depth: int) -> str:
    if depth == 0:
        return text
    prefix = "    │ " * depth
    return "\n".join(prefix + line for line in text.split("\n"))


def _add_line_numbers(code: str) -> str:
    lines = code.split("\n")
    w = len(str(len(lines)))
    return "\n".join(f"{str(i+1).rjust(w)} {line}" for i, line in enumerate(lines))


def _print_step(
    depth: int,
    step: int,
    max_steps: int,
    code: str,
    output: Optional[str],
    has_error: bool,
    usage: Usage,
) -> None:
    w = _term_width() - depth * 6
    title = f" Depth {depth} · Step {step}/{max_steps} "
    side = max(2, (w - len(title)) // 2)
    print(_indent("─" * side + title + "─" * side, depth))

    if code:
        numbered = _add_line_numbers(code)
        print(_indent(f"┌─ Python Code {'─' * max(0, w-17)}┐", depth))
        for line in numbered.split("\n"):
            print(_indent(f"│ {line}", depth))
        print(_indent(f"└{'─' * max(0, w-2)}┘", depth))
    else:
        print(_indent("No code generated. Stopping.", depth))

    if output is not None:
        label = "Error" if has_error else "Result"
        print(_indent(f"┌─ {label} {'─' * max(0, w-len(label)-4)}┐", depth))
        for line in output.split("\n"):
            print(_indent(f"│ {line}", depth))
        print(_indent(f"└{'─' * max(0, w-2)}┘", depth))

    parts = [
        f"{usage.prompt_tokens:,} prompt",
        f"{usage.completion_tokens:,} completion",
    ]
    if usage.cached_tokens:
        parts.append(f"{usage.cached_tokens:,} cached")
    if usage.reasoning_tokens:
        parts.append(f"{usage.reasoning_tokens:,} reasoning")
    cost_str = f"${usage.cost:.6f}" if usage.cost is not None else "Unknown"
    usage_line = "  ".join(parts) + f"  | Cost: {cost_str}"
    print(_indent(f"┌─ Usage {'─' * max(0, w-9)}┐", depth))
    print(_indent(f"│ {usage_line}", depth))
    print(_indent(f"└{'─' * max(0, w-2)}┘", depth))


def _print_final_result(result: Any, depth: int) -> None:
    w = _term_width() - depth * 6
    text = result if isinstance(result, str) else json.dumps(result, indent=2, default=str)
    print(_indent(f"╔═ ✔ Final Result {'═' * max(0, w-19)}╗", depth))
    for line in text.split("\n"):
        print(_indent(f"║ {line}", depth))
    print(_indent(f"╚{'═' * max(0, w-2)}╝", depth))


def print_global_usage(usage: Usage) -> None:
    w = _term_width()
    parts = [
        f"{usage.prompt_tokens:,} prompt",
        f"{usage.completion_tokens:,} completion",
    ]
    if usage.cached_tokens:
        parts.append(f"{usage.cached_tokens:,} cached")
    if usage.reasoning_tokens:
        parts.append(f"{usage.reasoning_tokens:,} reasoning")
    cost_str = f"${usage.cost:.6f}" if usage.cost is not None else "Unknown"
    line = "  ".join(parts) + f"  | Cost: {cost_str}"
    print(f"\n╔═ 📊 Global Usage (All Runs) {'═' * max(0, w-31)}╗")
    print(f"║ {line}")
    print(f"╚{'═' * max(0, w-2)}╝")
