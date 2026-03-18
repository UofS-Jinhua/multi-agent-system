# Agent Memory Models

This folder is reserved for optional local embedding/reranker models used by semantic RAG.

Current implementation status:

- The project currently uses a lightweight retrieval strategy (token-overlap similarity) and does not require a Hugging Face model yet.
- Therefore, this folder can stay empty for now.

When to place models here:

- If we upgrade to semantic retrieval (embeddings + vector search), download/store embedding model files under this folder.
- Recommended structure:
  - `agent_memory/models/embeddings/<model_name>/`
  - `agent_memory/models/reranker/<model_name>/`

Notes:

- Keep model binaries out of git (add to `.gitignore` if needed).
- Use environment variables to point runtime to model paths.
