import json
import os
import sys

USAGE = "Usage: fast-rlm-log <log-file.jsonl> [--stats]"


def _print_stats(log_path: str):
    with open(log_path) as f:
        entries = [json.loads(line) for line in f if line.strip()]

    if not entries:
        print("No log entries found.")
        return

    runs = {}
    for e in entries:
        rid = e.get("run_id", "unknown")
        if rid not in runs:
            runs[rid] = {"depth": e.get("depth", 0), "steps": 0}
        if e.get("event_type") in ("execution_result", "code_generated"):
            runs[rid]["steps"] += 1

    total_tokens = 0
    total_cost = 0.0
    for e in entries:
        u = e.get("usage")
        if u:
            total_tokens += u.get("total_tokens", 0) or 0
            total_cost += u.get("cost") or 0

    max_depth = max((e.get("depth", 0) for e in entries), default=0)
    roots = [r for r in runs.values() if r["depth"] == 0]

    print(f"Log entries:  {len(entries)}")
    print(f"Total runs:   {len(runs)}")
    print(f"Root runs:    {len(roots)}")
    print(f"Max depth:    {max_depth}")
    print(f"Total tokens: {total_tokens:,}")
    print(f"Total cost:   ${total_cost:.6f}")


def view_log():
    args = sys.argv[1:]
    if not args or args[0].startswith("-"):
        print(USAGE)
        sys.exit(1)

    log_path = os.path.abspath(args[0])
    if not os.path.exists(log_path):
        print(f"Error: file not found: {log_path}", file=sys.stderr)
        sys.exit(1)

    mode = args[1] if len(args) > 1 else "--stats"

    if mode == "--stats":
        _print_stats(log_path)
        return

    if mode == "--tui":
        print(
            "Error: the TUI log viewer (--tui) is not available in the pure-Python engine.\n"
            "Use --stats to view log statistics.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Unknown flag: {mode}")
    print(USAGE)
    sys.exit(1)
