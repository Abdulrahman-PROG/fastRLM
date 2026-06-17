# fast-rlm

[![PyPI](https://img.shields.io/pypi/v/fast-rlm)](https://pypi.org/project/fast-rlm/)

**Pure-Python Recursive Language Models.** An agent that solves hard problems by writing and running its own code — and spawning parallel sub-agents when the work is too large for one model call.

No Deno. No Node. No WebAssembly. Just Python.

---

## How it works

A normal LLM call has one shot: read the prompt, write an answer. An RLM has a **REPL loop**:

```
LLM writes code → code runs → output fed back → LLM writes more code → ...
```

This lets it handle inputs that are too large for any context window (it reads data programmatically, in chunks), and solve problems that require many steps (it can iterate, assert, retry).

When a task is too large even for one agent, the agent calls **`llm_query()`** to spawn a child agent. Children run in parallel, return typed values back into the parent's REPL, and never bloat the parent's context. This recursion is the "R" in RLM.

```
root agent
├── writes code, reads data, splits work
├── spawns child A  ──► solves piece A, returns value
├── spawns child B  ──► solves piece B, returns value
└── aggregates A + B, calls FINAL(result)
```

---

## Install

```bash
pip install fast-rlm
```

**Python 3.10+ only. No other runtime required.**

Optional dependencies:
```bash
pip install fast-rlm[mcp]   # MCP server support
pip install pydantic         # for Pydantic output schemas
```

### API key

```bash
export RLM_MODEL_API_KEY="sk-or-..."
```

By default fast-rlm routes through [OpenRouter](https://openrouter.ai), which gives you access to hundreds of models with one key. To use any other OpenAI-compatible endpoint:

```bash
export RLM_MODEL_BASE_URL="https://your-provider/v1"
```

---

## Quickstart

```python
import fast_rlm

result = fast_rlm.run("Generate 50 fruit names and count how many contain the letter r.")

print(result["results"])   # the agent's final answer
print(result["usage"])     # tokens and cost
print(result["log_file"])  # path to the JSONL trace
```

The agent will write Python in a loop until it calls `FINAL(answer)`. That value becomes `result["results"]`.

---

## The REPL

Inside the agent's Python environment, two things are always available:

**`FINAL(value)`** — call this to end the agent and return a result. The agent can call it at any step.

**`llm_query(context, schema=None, *, tools=None, mcp=None)`** — spawn a child agent. Returns an awaitable. The child gets its own fresh REPL, runs independently, and its result comes back as a Python value.

```python
# inside the agent's REPL code:

# spawn one child
names = await llm_query("List 50 fruit names. Return a Python list of strings.")

# spawn many children in parallel
counts = await batch_llm_query(
    llm_query(f"Count the letter r in: {names[:25]}"),
    llm_query(f"Count the letter r in: {names[25:]}"),
)

total = counts[0] + counts[1]
FINAL(total)
```

`batch_llm_query()` is the parallel fan-out primitive — use it instead of `asyncio.gather` for `llm_query` calls (the engine enforces this).

---

## Arbitrarily large inputs

The classic use case: a document too large for any context window.

```python
import fast_rlm

# This could be millions of tokens — no manual chunking needed.
transcripts = open("all_podcasts.txt").read()

result = fast_rlm.run(
    "Here are all podcast transcripts. "
    "Find every mention of AGI and summarize the five most interesting ones.\n\n"
    + transcripts
)
print(result["results"])
```

The agent will write code to search, filter, and chunk on its own.

---

## Structured output

Pass `output_schema` to enforce the exact shape of the agent's final answer. If the agent's `FINAL()` value doesn't match, it sees the validation errors and retries automatically within its step budget.

```python
import fast_rlm
from pydantic import BaseModel

class MovieVerdict(BaseModel):
    movie: str
    average_score: float
    consensus: str

result = fast_rlm.run(
    {
        "task": "Aggregate these reviews into a verdict.",
        "movie": "The Trail of Pixels",
        "reviews": [
            {"name": "Asha",  "score": 8, "text": "Tight pacing, great score."},
            {"name": "Bo",    "score": 6, "text": "Beautiful but plot is thin."},
            {"name": "Cyrus", "score": 9, "text": "An instant favorite."},
        ],
    },
    output_schema=MovieVerdict,
)

# result["results"] is a plain dict — Pydantic can re-parse it
verdict = MovieVerdict.model_validate(result["results"])
print(verdict.consensus)
```

`output_schema` accepts:

| What you pass | Example |
|---|---|
| Pydantic model | `output_schema=MovieVerdict` |
| Pydantic generic | `output_schema=list[MovieVerdict]` |
| Python primitive | `output_schema=int` |
| Raw JSON Schema dict | `output_schema={"type": "array", "items": {"type": "string"}}` |

When the query is a `dict`, the agent's first step shows a structured probe (keys + types + previews) instead of a raw string dump — so it can index `context["reviews"]` directly.

---

## Tools

Give the agent Python functions it can call inside its REPL. The agent sees the name, signature, and docstring — not the body. It calls them like normal functions.

```python
import fast_rlm

def get_stock_price(ticker: str) -> float:
    """Return the current price of a stock by ticker symbol."""
    import urllib.request, json
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    data = json.loads(urllib.request.urlopen(url).read())
    return data["chart"]["result"][0]["meta"]["regularMarketPrice"]

result = fast_rlm.run(
    "Compare the current price of AAPL, MSFT, and GOOGL. Which is highest?",
    tools=[get_stock_price],
)
print(result["results"])
```

**Two rules for tools:**

1. **Sub-agents don't inherit tools automatically.** The agent must pass them down explicitly in REPL code: `await llm_query("...", tools=[get_stock_price])`.
2. **Tools must be self-contained.** Put imports inside the function body. Don't close over REPL variables — each child runs in a fresh namespace where those don't exist.

**Async tools work too:**

```python
async def fetch_page(url: str) -> str:
    """Fetch a webpage and return its text content."""
    import httpx
    async with httpx.AsyncClient() as client:
        r = await client.get(url, timeout=10)
        return r.text
```

The agent calls async tools with `await fetch_page(url)`. The engine handles the event loop.

---

## Hiding credentials with `env_variables`

Tools often need API keys. Pass them through `env_variables` — they are injected into `os.environ` for every agent step and **never appear in the model's context or logs**.

```python
import os, fast_rlm

def search_web(query: str, top_k: int = 5) -> list[dict]:
    """Search the web via Exa and return the top results."""
    import os, urllib.request, json
    payload = json.dumps({"query": query, "numResults": top_k}).encode()
    req = urllib.request.Request(
        "https://api.exa.ai/search",
        data=payload,
        headers={
            "x-api-key": os.environ["EXA_API_KEY"],
            "Content-Type": "application/json",
        },
    )
    return json.loads(urllib.request.urlopen(req).read())["results"]

result = fast_rlm.run(
    "Find three recent papers on long-context language models and summarize each.",
    tools=[search_web],
    env_variables={"EXA_API_KEY": os.environ["EXA_API_KEY"]},
)
```

The key is never printed, logged, or passed to the model. The tool reads it with `os.environ["EXA_API_KEY"]` at call time.

---

## MCP servers

Connect any [Model Context Protocol](https://modelcontextprotocol.io) server and its tools appear in the agent's REPL automatically. Requires `pip install fast-rlm[mcp]`.

```python
import fast_rlm

result = fast_rlm.run(
    "Summarize the file /data/report.md in three bullet points.",
    mcp_servers={
        # stdio: fast-rlm spawns this process for you and kills it on exit
        "fs": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem", "/data"],
        },
        # http: the server must already be running at this URL
        "metrics": {
            "url": "http://localhost:3333/mcp",
            "headers": {"Authorization": "Bearer my-token"},
        },
    },
)
```

Inside the REPL the agent gets:

```python
# discovery
tools    = mcp_list_tools("fs")
schema   = mcp_tool_schema("fs.read_file")
resources = mcp_list_resources()

# calling
content  = await mcp_call("fs", "read_file", path="/data/report.md")
text     = await mcp_read_resource("file:///data/notes.txt", server="fs")
```

| Config key | Transport | Who runs the server? |
|---|---|---|
| `command` + `args` | stdio | fast-rlm spawns it |
| `url` | HTTP | you (must be running) |

---

## Configuration

```python
import fast_rlm

config = fast_rlm.RLMConfig()
config.primary_agent         = "minimax/minimax-m2.5"  # model for the root agent
config.sub_agent             = "minimax/minimax-m2.5"  # model for all children
config.max_depth             = 3                        # max levels of recursion
config.max_calls_per_subagent = 20                      # max LLM calls per agent
config.max_money_spent       = 0.50                     # hard USD budget cap
config.max_completion_tokens = 50_000                   # total token budget
config.max_prompt_tokens     = 200_000                  # total prompt token budget

result = fast_rlm.run("...", config=config)
```

You can also pass a plain dict:

```python
result = fast_rlm.run("...", config={"primary_agent": "openai/gpt-4o", "max_depth": 2})
```

All fields and their defaults:

| Field | Default | Description |
|---|---|---|
| `primary_agent` | `z-ai/glm-5` | Model for the root (depth 0) agent |
| `sub_agent` | `minimax/minimax-m2.5` | Model for all child agents |
| `max_depth` | `3` | Maximum recursion depth |
| `max_calls_per_subagent` | `20` | LLM calls allowed per agent before it times out |
| `truncate_len` | `2000` | Characters of REPL output shown to the LLM per step |
| `max_money_spent` | `0.2` | Hard USD cap across all agents in this run |
| `max_completion_tokens` | `50000` | Total completion tokens across all agents |
| `max_prompt_tokens` | `200000` | Total prompt tokens across all agents |
| `api_max_retries` | `3` | Retries per LLM API call on failure |
| `api_timeout_ms` | `600000` | Timeout per LLM API call in milliseconds |
| `enable_tools` | `True` | Whether user-defined tools are available |
| `enable_structured_io` | `True` | Whether `output_schema` is enforced |
| `enable_compression_guard` | `True` | Whether the delegation compression check is active |

### Compression guard

When an agent calls `llm_query(child_context)` and `child_context` is ≥ 60% the size of the parent's own context, the engine pauses and asks the LLM: *"Is this a genuine delegation or are you passing your context unchanged?"* If the LLM says no, the call is rejected and the parent must compress first. This prevents runaway token costs from naively delegating huge contexts.

---

## `fast_rlm.run()` — full signature

```python
fast_rlm.run(
    query,              # str or dict
    prefix=None,        # str — log filename prefix
    config=None,        # RLMConfig or dict of overrides
    output_schema=None, # Pydantic class, Python type, or JSON Schema dict
    tools=None,         # list of Python callables
    env_variables=None, # dict[str, str] — injected into os.environ each step
    mcp_servers=None,   # dict[str, dict] — MCP server configs
    llm_kwargs=None,    # dict — extra params forwarded to every LLM API call
)
```

Returns:
```python
{
    "results":  ...,          # the value passed to FINAL()
    "usage": {
        "prompt_tokens":     int,
        "completion_tokens": int,
        "total_tokens":      int,
        "cached_tokens":     int,
        "reasoning_tokens":  int,
        "cost":              float | None,
    },
    "log_file": "logs/prefix_timestamp.jsonl",
}
```

---

## Logs

Every run writes a `.jsonl` file to `logs/`. Each line is one step: agent ID, depth, step number, code, output, usage, and timestamps.

```bash
# print a token/cost summary
fast-rlm-log logs/my_run_xxx.jsonl --stats

# print an agent timeline (shows parallelism, depth, duration)
python scripts/agent_timeline.py logs/my_run_xxx.jsonl
```

---

## Examples

| File | What it demonstrates |
|---|---|
| [`examples/count_letters.py`](examples/count_letters.py) | Basic subagent delegation — generate data in one agent, process in another |
| [`examples/parallel_r_count.py`](examples/parallel_r_count.py) | Explicit parallel fan-out with `batch_llm_query` |
| [`examples/structured_io.py`](examples/structured_io.py) | Dict input + Pydantic output schema with auto-retry on validation failure |
| [`examples/http_smoke_test.py`](examples/http_smoke_test.py) | Sync tool that makes HTTP requests |
| [`examples/http_smoke_test_async.py`](examples/http_smoke_test_async.py) | Async tool with `httpx` |
| [`examples/env_secret_vault.py`](examples/env_secret_vault.py) | Hiding credentials with `env_variables` |
| [`examples/mcp_wikipedia_research.py`](examples/mcp_wikipedia_research.py) | Two MCP servers: fetch + filesystem |
| [`examples/book_rec_with_exa.py`](examples/book_rec_with_exa.py) | Web search tool for live recommendations |
| [`examples/tools_market_scanner.py`](examples/tools_market_scanner.py) | Multiple tools + parallel subagents |
| [`examples/podcast.py`](examples/podcast.py) | Long audio transcript processing |
| [`examples/vertex_ai.py`](examples/vertex_ai.py) | Using a Vertex AI endpoint via `RLM_MODEL_BASE_URL` |

---

## Tips

- **Put the task at the top or bottom of the prompt.** The agent sees output truncated from the end, so don't bury the task in the middle of a large document.
- **Use coding-strong models.** The agent writes Python — benchmarks like HumanEval and LiveCodeBench matter more than chat benchmarks here.
- **Start with tight limits.** Set `max_money_spent=0.05` and `max_calls_per_subagent=10` while developing. Read the log to see what the agent is doing before scaling up.
- **Label your structured data.** Wrap CSV/JSON/XML in fenced code blocks and name the format in the prompt. The agent treats the REPL like a notebook — clear comments and structure help.
- **Make tools self-contained.** Import inside the function body. Don't close over outer variables. Every child agent gets a fresh namespace.

---

## Contributing

- **Small, focused PRs only.** Large refactors will not be accepted.
- **Open an issue first for new features.** Discuss the design before writing any code.
- **No bulk-generated boilerplate.** AI-assisted code is fine. Unreviewed mass generation is not.

## License

MIT — see [LICENSE](LICENSE).
