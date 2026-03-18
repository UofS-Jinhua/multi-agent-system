# Agent Memory (Domain Retrieval)

This module provides optional retrieval of similar historical Q/A pairs from `User_Data/*.jsonl`.

## Behavior

- Runs only when enabled.
- Runs only for configured domains (default: mathematics, physics).
- Uses lightweight lexical similarity (F1-style token overlap).
- Lets the router choose between:
  - direct answer (no retrieval)
  - retrieval-augmented answer (inject top-K examples in prompt)

## Environment Variables

- `AGENT_MEMORY_ENABLED` (default: `true`)
- `AGENT_MEMORY_DOMAINS` (default: `mathematics,physics`)
- `AGENT_MEMORY_TOP_K` (default: `3`)
- `AGENT_MEMORY_MIN_SIMILARITY` (default: `0.33`)
- `AGENT_MEMORY_MAX_EXAMPLES_CHARS` (default: `2200`)
