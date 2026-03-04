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
- Fallback answers are stored in MySQL for future training.

## Root-Level Components

- `api_gateway.py`: Public FastAPI entrypoint (`POST /ask`). Handles concurrent requests with threadpool offloading.
- `classifier.py`: Domain classifier and first routing decision logic.
- `agent_router.py`: Expert verification and final answer dispatch, including fallback handling.
- `knowledge_base.py`: MySQL storage + fallback clients (`TeacherClient`, `GeminiClient`).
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

2. Initialize DB once:

```bash
python Setup/setup_mysql.py
```

3. Launch full system:

```bash
python start_multi_agents.py
```

4. Ask a question:

```bash
curl -X POST http://localhost:8080/ask \
    -H "Content-Type: application/json" \
    -d '{"question":"Solve x^2 - 5x + 6 = 0"}'
```

## Environment Variables

Set in `.env` (optional values shown with defaults):

- `MYSQL_HOST` (default `localhost`)
- `MYSQL_PORT` (default `3306`)
- `MYSQL_USER` (default `root`)
- `MYSQL_PASSWORD`
- `MYSQL_DB` (default `multi_agent_db`)
- `TEACHER_URL` (default `http://localhost:8004`)
- `GOOGLE_API_KEY` (only needed for Gemini backup)

## Important Notes

- Internal classifier/router communication expects JSON-formatted responses.
- `server_llamacpp.py` uses Qwen ChatML and stop token `<|im_end|>`.
- Context window is configured to `81920` tokens in `server_llamacpp.py`.
- If a model path is missing, launcher warns and skips that role.

## Testing

Run demos:

```bash
python Tests/demo_classifier.py --simple
python Tests/demo_classifier.py
python Tests/demo_routing.py
```
