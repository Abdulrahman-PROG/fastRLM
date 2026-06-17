"""Demonstrates using fast-rlm with Vertex AI (Google Gemini).

Point RLM_MODEL_BASE_URL at a Vertex AI OpenAI-compatible endpoint and set
RLM_MODEL_API_KEY to a valid access token (or use a proxy that handles auth).

Example environment setup:
    export RLM_MODEL_BASE_URL="https://us-central1-aiplatform.googleapis.com/v1beta1/projects/YOUR_PROJECT/locations/us-central1/endpoints/openapi"
    export RLM_MODEL_API_KEY="$(gcloud auth print-access-token)"
"""

import fast_rlm

config = fast_rlm.RLMConfig()
config.primary_agent = "google/gemini-2.5-flash"
config.sub_agent = "google/gemini-2.5-flash"
config.max_depth = 2
config.max_calls_per_subagent = 10
config.max_money_spent = 0.50

result = fast_rlm.run(
    "Generate 30 random fruit names. Then count how many contain the letter 'r'. "
    "Return the count as your final answer.",
    config=config,
    prefix="vertex_ai",
)

print("\n=== RESULT ===")
print(result["results"])
print("\nLOG:", result.get("log_file"))
print("USAGE:", result.get("usage"))
