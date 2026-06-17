# An RLM (Recursive Language Model) is an agent that can spawn sub-agents to
# break hard problems into smaller pieces, each solved independently and in parallel.
# This file shows four patterns — uncomment one block at a time and run:
#   python quickstart.py
#
# Prerequisites:
#   pip install fast-rlm
#   export RLM_MODEL_API_KEY="your-openrouter-or-compatible-key"

import fast_rlm


# ── Example 1 — Basic question ───────────────────────────────────────────────
# The simplest use: ask a plain question.
# The RLM uses a primary agent that can spawn sub-agents if it needs to.
# Uncomment to run:

# result = fast_rlm.run("What are the three largest moons of Jupiter and their diameters?")
# print("Result:", result["results"])


# ── Example 2 — Long text (beyond normal context) ────────────────────────────
# RLMs handle inputs that exceed a single model's context window by chunking
# and delegating — the primary agent breaks the work across sub-agents.
# Uncomment to run:

# long_text = "Paris " * 5000  # simulate a large document
# result = fast_rlm.run(
#     f"Count how many times the word 'Paris' appears in this text:\n\n{long_text}",
#     prefix="long_text",
# )
# print("Result:", result["results"])


# ── Example 3 — Structured output ────────────────────────────────────────────
# Pass output_schema to enforce the shape of the agent's final answer.
# The agent retries automatically if its output doesn't match the schema.
# Uncomment to run:

# schema = {
#     "type": "object",
#     "properties": {
#         "capital": {"type": "string"},
#         "population_millions": {"type": "number"},
#         "currency": {"type": "string"},
#     },
#     "required": ["capital", "population_millions", "currency"],
# }
# result = fast_rlm.run("Return facts about France.", output_schema=schema)
# print("Result:", result["results"])


# ── Example 4 — Custom tool ───────────────────────────────────────────────────
# Define a Python function and hand it to the agent via tools=[].
# The agent can call it inside its REPL as many times as needed.
# Uncomment to run:

# def word_count(text: str) -> int:
#     """Return the number of words in text."""
#     return len(text.split())
#
# result = fast_rlm.run(
#     "Use the word_count tool to count words in 'Hello world from fast-rlm'.",
#     tools=[word_count],
# )
# print("Result:", result["results"])
