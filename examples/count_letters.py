"""Count occurrences of a letter across many words — parallel subagent example.

The agent spawns a subagent to generate 50 fruit names, then counts the letter
'r' in each name. Shows how RLMs decompose work across recursive agents.
"""

import fast_rlm

if __name__ == "__main__":
    query = (
        "Generate names of 50 fruits and return a dictionary of each name and "
        "the number of r in each fruit. Ensure that there are 50 fruits before "
        "returning the output by first asserting that it does! "
        "Generate the names using a subagent!"
    )

    config = fast_rlm.RLMConfig()
    config.primary_agent = "minimax/minimax-m2.5"
    config.sub_agent = "minimax/minimax-m2.5"
    config.max_completion_tokens = 2000

    data = fast_rlm.run(query, config=config, prefix="count_letters")
    print("Result:", data.get("results"))
    print("Log file:", data.get("log_file"))
