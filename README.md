# Multi-Agent LLM System

High-throughput local multi-agent QA system with classifier routing, expert verification, and fallback.

Fine-tuning/data repo: https://github.com/UofS-Jinhua/Agents_Fine-Tune.git

## Architecture

Current request flow:

`User -> API Gateway (8080) -> Classifier (7999) -> Expert Agent (8000/8002) -> Router Verification -> Teacher Fallback (8004) -> Gemini Backup`

- `Classifier` chooses a target domain.
- `Router` asks the chosen expert to self-check domain fit.
- If expert interaction fails, router falls back to `Teacher` (local Qwen 30B).
- If teacher is unavailable, router optionally falls back to Gemini API.
- All responses are logged as JSONL in `User_Data/` for future fine-tuning.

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

## Important Notes

- Internal classifier/router communication expects JSON-formatted responses.
- `server_llamacpp.py` uses Qwen ChatML and stop token `<|im_end|>`.
- Context window is configured to `81920` tokens in `server_llamacpp.py`.
- If a model path is missing, launcher warns and skips that role.
- Collected data is written to source-specific JSONL files in `User_Data/`:
  - `agent_responses.jsonl`
  - `teacher_responses.jsonl`
  - `gemini_responses.jsonl`

## Testing

Run demos:

```bash
python Tests/demo_classifier.py --simple
python Tests/demo_classifier.py
python Tests/demo_routing.py
```
