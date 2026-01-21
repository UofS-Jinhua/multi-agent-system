# Multi-Agent Deployment System

## 🚀 Quick Start

1.  **Dependencies**: `pip install -r requirements.txt`
2.  **Database**: `python setup_mysql.py` (Must run once)
3.  **Launch**: `python start_multi_agents.py`
4.  **Use**: Send POST requests to `http://localhost:8080/ask`

## 🏗️ Architecture

A high-throughput, parallelized Multi-Agent architecture.

```mermaid
graph LR
    User -->|POST /ask| Gateway[API Gateway (8080)]
    Gateway -->|Async Thread| Classifier[Classifier Agent (7999)]
    Classifier -->|Route| Router[Verification Router]
    Router -->|If Math| Math[Math Expert (8000)]
    Router -->|If Physics| Phys[Physics Expert (8002)]
    Math & Phys -.->|Fallback| Gemini[Gemini API]
    Gemini -.->|Save| DB[(MySQL)]
```

- **Concurrency**: Gateway handles requests in parallel threads.
- **Parallelism**: Different expert agents run as independent processes.

## 🧩 Key Components

| Component      | File                 | Port  | Description                                                      |
| :------------- | :------------------- | :---- | :--------------------------------------------------------------- |
| **Gateway**    | `api_gateway.py`     | 8080  | Single entry point. Manages concurrent request handling.         |
| **Classifier** | `classifier.py`      | 7999  | Analyzes question domain. Delegates to Router.                   |
| **Router**     | `agent_router.py`    | N/A   | Verifies domain match. Retries if wrong agent. Handles Fallback. |
| **Agents**     | `server_llamacpp.py` | 8000+ | Independent LLM servers (Math, Physics, etc.).                   |
| **Knowledge**  | `knowledge_base.py`  | N/A   | Manages MySQL storage and Gemini API fallback.                   |

## 🛠️ Configuration

- **`.env`**: Store secrets here (`GOOGLE_API_KEY`, `MYSQL_PASSWORD`).
- **`requirements.txt`**: Python dependencies.
- **`setup_mysql.py`**: Initializes the database schema.

## 🎓 Fine-Tuning

Scripts in `Training/` directory allow fine-tuning the Classifier model.

- `train_classifier.py`: For Hugging Face models (standard SFT).
- `train_classifier_gguf.py`: For GGUF models directly (using `llama.cpp` tools).

## ⚠️ Important Rules

1.  **JSON Only**: All internal agent communication uses strict JSON.
2.  **Fallback**: If an agent fails or crashes, the system **must** fallback to Gemini transparently.
3.  **Ports**: Ensure ports 7999, 8000, 8002, 8080 are free before starting.
