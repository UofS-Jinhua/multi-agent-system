# Local Multi-Agent LLM System

> **Technical Report (PDF):** [A Local Multi-Agent LLM System: Specialist Routing, Memory Retrieval, CoT Distillation, and a Federated LoRA Roadmap](paper/Multi_agent_system.pdf)

Local-first multi-agent QA system with QLoRA-tuned domain classification, specialist self-check routing, lexical episodic memory, local teacher fallback with `/teacher` preference logging, and offline CoT rejection-sampling distillation.

- **Fine-tuning & dataset repo:** https://github.com/UofS-Jinhua/Agents_Fine-Tune
- **Key prototype results** (full breakdown & limitations in [paper/Multi_agent_system.pdf](paper/Multi_agent_system.pdf)):
  - **4B Classifier (`Qwen3-4B` QLoRA):** `100%` on Math & Physics (`94.33%` overall on 300-question test set; 0 JSON parse failures).
  - **8B Specialists (`Qwen3-8B` raw non-CoT SFT vs. base):** eliminated runaway `<think>` truncations (`5% → 0%` Math, `18% → 0%` Physics; `18.4× / 3.7×` shorter), but erased `<think>` reasoning and dropped GSM8K exact match (`95% → 83%`).
  - **Offline CoT Distillation (`Qwen3-30B-A3B`, N=4 rejection sampling):** `97.46%` verified answers (`4,873/5,000`) and `99.14%` closed `<think>` blocks (`5.9×` shorter than base 8B); data audit identified stray `<tool_call>` tags in `54.38%` of records requiring cleanup prior to student retraining.
  - **Standalone LoRA Export:** `167 MB` PEFT adapter vs. `4.7 GB` merged `Q4_K_M` GGUF (`~28×` smaller).

## Architecture

Current request flow:

`User -> API Gateway (8080) -> Classifier (7999) -> Expert Agent (8000/8002) -> Router Verification -> Teacher Fallback (8004) -> Gemini Backup`

- `Classifier` chooses a target domain.
- `Router` asks the chosen expert to self-check domain fit.
- If expert interaction fails, router falls back to `Teacher` (local Qwen 30B).
- If teacher is unavailable, router optionally falls back to Gemini API.
- All responses are logged as JSONL in `User_Data/` for future fine-tuning.
- Math/Physics experts can optionally use domain memory retrieval (RAG-style) from prior logs before answering.

## How The Process Works

1. A client sends `POST /ask` to the API Gateway on port `8080`.
2. The gateway forwards the question to the classifier workflow.
3. The classifier predicts domain and selects an initial expert endpoint.
4. The router asks that expert and also verifies domain fit (`route_question`) to avoid wrong-agent answers.
5. If the expert call fails, fallback order is fixed:

- First: local Teacher model (`TEACHER_URL`, default `http://localhost:8004`)
- Second: Gemini API (only if `GOOGLE_API_KEY` is configured)

6. The final response (from local expert, Teacher, or Gemini) is returned to the user.
7. The system writes one JSONL training record with question, classification, routing details, answer, and source.
8. Records are separated by source in `User_Data/`:

- `agent_responses.jsonl`
- `teacher_responses.jsonl`
- `gemini_responses.jsonl`
- `preference_data.jsonl` (paired rejected-expert & chosen-teacher records from CLI `/teacher` overrides)

## Domain Memory Retrieval (RAG-Style)

The router supports optional retrieval for domain experts:

1. Classifier and router choose the final expert as usual.
2. If final domain is enabled (default: mathematics, physics), router searches similar historical Q/A from `User_Data/*.jsonl`.
3. Router makes a policy decision:

- If best similarity is high enough, inject retrieved examples into the final prompt.
- Injection is constrained by both count and size limits.
- Examples with malformed think tags (e.g., `<think>` without `</think>`) are skipped.
- Think-tag content is stripped from injected examples.
- Otherwise, answer directly with the current structure.

4. Response logs include retrieval diagnostics (`used`, `retrieved_count`, `injected_count`, `top_score`, `latency_ms`).

Current v1 note:

- This implementation is retrieval-augmented but model-free (lexical similarity), so no Hugging Face model download is required yet.
- If you later enable semantic RAG (embedding/reranker), place local model files in `agent_memory/models/`.

Implementation location: `agent_memory/`

- `agent_memory/retriever.py`
- `agent_memory/policy.py`
- `agent_memory/formatter.py`
- `agent_memory/config.py`

## Root-Level Components

- `api_gateway.py`: Public FastAPI entrypoint (`POST /ask`). Handles concurrent requests with threadpool offloading.
- `classifier.py`: Domain classifier and first routing decision logic.
- `agent_router.py`: Expert verification and final answer dispatch, including fallback handling.
- `knowledge_base.py`: JSONL storage + fallback clients (`TeacherClient`, `GeminiClient`).
- `server_llamacpp.py`: OpenAI-compatible llama.cpp server for each model role.
- `start_multi_agents.py`: Process launcher for Classifier, experts, Teacher, and Gateway.
- `start_agents.sh`: Linux wrapper to fix `GLIBCXX`/`LD_LIBRARY_PATH` issues before launching.
- `requirements.txt`: Python dependencies.

## Default Roles And Ports

- `7999`: `Classifier` (`models/classifier_model_q4_k_m.gguf`)
- `8000`: `Math-Expert` (`models/math_model_q4_k_m.gguf`)
- `8002`: `Physics-Expert` (`models/physics_model_q4_k_m.gguf`)
- `8004`: `Teacher` (`models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf`)
- `8080`: `API Gateway`

## Quick Start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Launch full system:

```bash
python start_multi_agents.py
```

3. Ask a question:

```bash
curl -X POST http://localhost:8080/ask \
    -H "Content-Type: application/json" \
    -d '{"question":"Solve x^2 - 5x + 6 = 0"}'
```

## Environment Variables

Set in `.env` (optional values shown with defaults):

- `TEACHER_URL` (default `http://localhost:8004`)
- `GOOGLE_API_KEY` (only needed for Gemini backup)

Domain memory retrieval:

- `AGENT_MEMORY_ENABLED` (default `true`)
- `AGENT_MEMORY_DOMAINS` (default `mathematics,physics`)
- `AGENT_MEMORY_TOP_K` (default `3`)
- `AGENT_MEMORY_MIN_SIMILARITY` (default `0.33`)
- `AGENT_MEMORY_MAX_EXAMPLES_CHARS` (default `2200`)
- `AGENT_MEMORY_MAX_INJECTED_EXAMPLES` (default `2`)

## Important Notes

- Internal classifier/router communication expects JSON-formatted responses.
- `server_llamacpp.py` uses Qwen ChatML and stop token `<|im_end|>`.
- Context window is configured to `81920` tokens in `server_llamacpp.py`.
- If a model path is missing, launcher warns and skips that role.
- Collected data is written to source-specific JSONL files in `User_Data/`:
  - `agent_responses.jsonl`
  - `teacher_responses.jsonl`
  - `gemini_responses.jsonl`
  - `preference_data.jsonl`

## Testing

Run demos:

```bash
python Tests/demo_classifier.py --simple
python Tests/demo_classifier.py
python Tests/demo_routing.py
```

## Reset Logs After Fine-Tuning

After a fine-tuning cycle, you can archive or clear active logs to start collecting a new round of data:

```bash
python User_Data/reset_training_logs.py --mode archive --yes
python User_Data/reset_training_logs.py --mode purge --yes
```

- `archive`: moves active `User_Data/*.jsonl` into `User_Data/archive/<timestamp>/`
- `purge`: deletes active `User_Data/*.jsonl`

## License

The source code in this repository is licensed under the [MIT License](LICENSE).
Bundled or derived evaluation/distillation dataset samples remain subject to their respective upstream dataset licenses (`openai/gsm8k`: MIT; `camel-ai/physics` and `tatsu-lab/alpaca`: CC BY-NC 4.0).
