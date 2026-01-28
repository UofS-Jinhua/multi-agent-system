# Multi-Agent LLM System

## System Architecture

This is a **two-tier intelligent routing system** that runs multiple LLM instances with automatic question routing:

1. **Classifier Tier** (port 7999): Lightweight 4B model that performs initial domain classification
2. **Specialist Agents** (ports 8000+): Domain-specific 8B models with optional router verification

```
User → Classifier (Qwen 4B) → Specialist Agent (Qwen 8B) → [Optional: Router Verification] → Answer
```

#### Fine-tuning and Data gathering Repo: https://github.com/UofS-Jinhua/Agents_Fine-Tune.git

### Core Components

- **[server_llamacpp.py](server_llamacpp.py)**: FastAPI server wrapping llama-cpp-python, provides OpenAI-compatible API endpoints. Uses Qwen ChatML format (`<|im_start|>system/user/assistant<|im_end|>`).
- **[classifier.py](classifier.py)**: Entry point that classifies questions and routes to appropriate agents. Does NOT answer questions itself.
- **[agent_router.py](agent_router.py)**: Secondary verification layer where agents can self-assess domain fit and redirect if needed.
- **[start_multi_agents.py](start_multi_agents.py)**: Orchestrator that launches multiple server instances with distinct models, ports, and system prompts.

## Key Patterns

### Agent Registration

All agents must be registered in BOTH `classifier` and `router` when using verification mode:

```python
classifier.register_agent(name="Math-Expert", url="http://localhost:8000",
                         domain="mathematics", description="Expert in math...")
router.register_agent(name="Math-Expert", url="http://localhost:8000",
                     domain="mathematics", description="Expert in math...")
```

### Response Parsing Resilience

Classification responses require extensive cleanup (see [classifier.py#L86-L101](classifier.py#L86-L101)):

- Remove `<think>` tags that models sometimes inject
- Strip markdown code blocks (```json)
- Extract JSON from mixed-format responses
- Always include fallback logic for parse failures

### Gemini Fallback & Knowledge Collection

When a specialist agent cannot answer a question (outside their domain or insufficient knowledge):

1. **Fallback to Gemini**: The agent sends the question to Google's Gemini API (using `gemini-3-flash`)
2. **Wait for Response**: System waits for Gemini's answer before responding to user
3. **Store for Fine-tuning**: Both question and Gemini's response are stored in a **MySQL database** for later model fine-tuning

**Configuration**:

- Uses `.env` file for credentials (`GOOGLE_API_KEY`, `MYSQL_HOST`, etc.)
- Requires running `setup_mysql.py` once to initialize the database schema.

This creates a continuous learning loop where unanswerable questions become training data to improve the local models.

### Model Format Requirements

- **Models**: GGUF format only (quantized for llama.cpp)
- **Prompt Format**: Qwen ChatML with stop token `<|im_end|>`
- **GPU Offloading**: Uses `n_gpu_layers=-1` to offload all layers to GPU
- **Context**: Fixed at 4096 tokens per agent

## Development Workflows

### Starting the System

```bash
python start_multi_agents.py
```

This launches all configured agents in parallel. Check console output for errors during startup - first 20 lines are captured per agent.

### Running Tests

```bash
# Simple classifier routing (no verification)
python Tests/demo_classifier.py --simple

# Full two-tier system with router verification
python Tests/demo_classifier.py

# Agent routing demonstration
python Tests/demo_routing.py
```

### Adding New Agents

In [start_multi_agents.py](start_multi_agents.py), add a new agent configuration:

```python
launcher.add_server(
    name="Code-Expert",
    model_path="./models/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf",
    port=8004,
    system_prompt="You are a programming expert..."
)
```

Then register it in your classifier/router initialization code.

## Critical Implementation Details

### JSON Response Enforcement

Classifier prompts must explicitly prevent model reasoning artifacts:

- Include "Output ONLY valid JSON. No thinking tags, no extra text."
- Use stop sequences: `["</think>", "\n\n\n", "}\n\n"]`
- Set low temperature (0.1) for classification tasks

### Error Handling

- Classification failures fall back to first registered agent with 0.3 confidence
- HTTP timeouts are set to 30s for classification, 60s for full answers
- Server startup monitors first 20 lines for errors before backgrounding output

### Port Allocation Strategy

- 7999: Dedicated classifier (4B model - fast routing)
- 8000+: Specialist agents (8B models - accurate answers)
- Each port runs independent model instance with isolated system prompt

## Project Structure Conventions

- **Models**: Store GGUF files in `models/<model-name>-GGUF/` directory
- **Tests**: Demo scripts show usage patterns, not unit tests
- **System Prompts**: Configure per-agent behavior via `system_prompt` parameter in launcher
- **Dependencies**: Managed via `requirements.txt`. Install with `pip install -r requirements.txt`.
- **Configuration**: Environment variables managed in `.env` file (not committed to git).

## Integration Points

- **API Format**: OpenAI-compatible `/v1/chat/completions` endpoint
- **Agent Communication**: HTTP POST with JSON messages format
- **Model Backend**: llama-cpp-python with GPU acceleration (CUDA/Metal)
- **Concurrency**: Each agent runs in separate subprocess with stdout capture
- **External LLM Fallback**: Gemini API integration for handling out-of-domain questions
- **Database Storage**: Questions and responses stored in MySQL for fine-tuning pipeline

## Common Gotchas

1. **Model Loading**: Verify GGUF file paths exist before starting - no auto-download
2. **GPU Memory**: Running multiple 8B models simultaneously requires significant VRAM
3. **Port Conflicts**: Ensure ports 7999, 8000, 8002+ are available before starting
4. **Stop Tokens**: Qwen models require `<|im_end|>` stop token to prevent overgeneration
5. **Response Cleanup**: Always handle model responses that include reasoning artifacts (`<think>` tags)
