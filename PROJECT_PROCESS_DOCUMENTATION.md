# Multi-Agent System: Full Process and Script Documentation

## 1) What this project is

This repository implements a local multi-agent question answering system with:

- A gateway API for client requests.
- A classifier model that chooses a domain.
- Domain expert agents (math, physics).
- Agent-to-agent verification routing (self-check + redirect loop).
- Fallback chain when local experts fail:
  1. Local teacher model (Qwen 30B role)
  2. Gemini API (cloud backup)
- JSONL logging for future fine-tuning and retrieval.
- Optional domain memory retrieval (RAG-style) from previous logs.

The system is designed so each model role runs as an independent process on its own port.

## 2) End-to-end runtime process

Request path in production mode:

1. Client sends POST /ask to gateway (port 8080).
2. Gateway calls classifier.ask(question) in a threadpool.
3. Classifier sends question to classifier model server (port 7999) to predict domain JSON.
4. Classifier maps domain to an initial target expert URL.
5. Router starts from that expert and asks the current expert to self-check domain fit.
6. Router may redirect to another expert based on suggested_domain (up to max_hops).
7. Router optionally injects retrieval examples into prompt for allowed domains.
8. Router asks final expert for answer.
9. If expert call fails:
   1. Try local teacher model (usually port 8004)
   2. If teacher unavailable, try Gemini API
10. Final response is returned to caller.
11. A structured JSONL record is written to User_Data by source file.

## 3) Core runtime components

### 3.1 api_gateway.py

Role:

- Public HTTP entrypoint for clients.

How it works:

- FastAPI app with CORS enabled.
- Creates one QuestionClassifier instance.
- Registers known agents with fixed URLs/domains.
- POST /ask takes question payload and runs classifier.ask in run_in_threadpool to avoid blocking the event loop.
- GET /health returns gateway status plus registered agents.

Why threadpool is used:

- Classifier and routing logic are blocking network calls (requests library). Threadpool keeps API responsive for concurrent requests.

### 3.2 classifier.py

Role:

- Entry orchestrator. It does first-stage domain classification and then delegates answering to router.

How classification works:

- Builds a prompt listing registered domains and descriptions.
- Calls classifier_url /v1/chat/completions.
- Expects strict JSON with domain, confidence, reasoning.
- Cleans model output by removing think tags and markdown code fences.
- Parses JSON robustly with fallback extraction from first { ... } span.
- Maps domain to registered expert by exact domain match.
- If no domain match or parsing fails, uses first registered expert as fallback target.

How final answering works:

- classify_and_route(question) returns initial target.
- Logs low confidence (< 0.4) but still proceeds to router verification.
- Calls router.ask_with_routing(question, target_url).
- Returns payload that includes:
  - classification
  - answer
  - source (local_agent/teacher/gemini)
  - retrieval metadata
  - routing details
  - error if any

Persistence behavior:

- Writes one structured record via db.add_record.
- Record includes metadata/input/classification/routing/response/diagnostics.

### 3.3 agent_router.py

Role:

- Verification router and fallback controller.

How routing works:

- route_question(question, from_agent_url, max_hops=3)
- At each hop:
  - Ask current expert: Is this your domain?
  - Expect JSON: is_my_domain, suggested_domain, confidence, reasoning.
  - If yes, stop and keep current agent.
  - If no, map suggested_domain to another registered expert and hop.
- Stops when accepted, max hops reached, or no better mapping exists.

How expert self-check is implemented:

- classify_question sends a classification prompt to the current expert itself.
- Same robust cleanup/parsing approach as classifier.
- If classification call fails, defaults to keeping current expert.

RAG-style memory injection process:

- Router reads MemoryConfig from env.
- If enabled and final domain allowed:
  - Retrieve top-k similar historical Q/A from User_Data JSONL using DomainMemoryRetriever.
  - If top similarity >= min_similarity (policy), build retrieval context prompt with examples.
  - Otherwise ask with original question directly.
- retrieval_meta tracks used flag, count, top_score, strategy, latency.

Answer and fallback chain:

- Primary: final expert /v1/chat/completions.
- On any error/non-200:
  1. teacher.ask(question)
  2. if teacher fails: gemini.ask(question)
- Returns source value showing actual responder.
- Optionally logs records when log_response=True.

### 3.4 knowledge_base.py

Role:

- Central logging + fallback clients.

Database class (JSONL storage, despite name):

- Creates User_Data directory.
- Writes records with thread lock for safe concurrent appends.
- Normalizes source into one of:
  - local_agent
  - teacher
  - gemini
- Writes to source-specific files:
  - agent_responses.jsonl
  - teacher_responses.jsonl
  - gemini_responses.jsonl

TeacherClient:

- Calls local teacher server /v1/chat/completions.
- Default TEACHER_URL env fallback is http://localhost:8004.

GeminiClient:

- Calls Gemini REST generateContent endpoint.
- Requires GOOGLE_API_KEY.
- Used only as secondary backup in router chain.

Important note:

- setup_mysql.py exists, but current runtime persistence uses JSONL files, not MySQL writes.

### 3.5 server_llamacpp.py

Role:

- Generic OpenAI-compatible model server process for each role.

How it works:

- FastAPI app with startup lifespan that loads GGUF through llama_cpp.Llama.
- Exposes:
  - /v1/chat/completions
  - /v1/completions
  - /v1/models
  - /health
- Formats chat messages into Qwen ChatML:
  - <|im_start|>role ... <|im_end|>
- Appends assistant header before generation.
- Uses stop token <|im_end|> for chat.
- Supports optional default system prompt injection if caller did not pass one.

### 3.6 start_multi_agents.py

Role:

- Multi-process launcher for classifier, experts, teacher, and gateway.

How it works:

- Defines ServerConfig for each role.
- Detects GPU count via nvidia-smi.
- Adds server roles with model path, port, prompt, and runtime params.
- Spawns each server_llamacpp process via subprocess.
- Captures startup logs and streams stdout in background threads.
- Applies Linux LD_LIBRARY_PATH fixes to avoid Anaconda GLIBCXX conflicts.
- Starts gateway last.
- Keeps main process alive until Ctrl+C, then terminates all children.

Default role map in launcher:

- Classifier: port 7999
- Math expert: port 8000
- Physics expert: port 8002
- Teacher: port 8004
- Gateway: port 8080

### 3.7 start_agents.sh

Role:

- Linux wrapper to launch the system with safe linker settings.

How it works:

- Prepends CUDA/system libs to LD_LIBRARY_PATH.
- Removes anaconda paths from LD_LIBRARY_PATH.
- Sets LD_PRELOAD to system libstdc++.so.6.
- Executes start_multi_agents.py.

## 4) How classifier logic actually behaves

Classifier behavior details:

1. Input question arrives at classifier.ask.
2. It prompts classifier model with available domains from registered agents.
3. It expects strict JSON and performs cleanup for noisy output patterns:
   - think tags
   - markdown fenced blocks
   - extra text around JSON
4. It resolves domain -> target agent URL.
5. It does not trust itself fully. Even high confidence only picks initial target; router still verifies with experts.
6. It packages final response from router and logs one training record.

Why this design is useful:

- Classifier mistakes are recoverable because router can redirect after expert self-check.

## 5) How agent routing works in depth

Routing objective:

- Prevent wrong-domain answers by asking each expert to verify domain ownership.

Hop loop logic:

1. Current expert classifies whether question is in-domain.
2. If in-domain -> stop.
3. Else read suggested_domain and try to map to another registered expert.
4. Repeat until accepted or limits reached.

Potential behavior in edge cases:

- If classification JSON is malformed or request fails, router keeps current expert.
- If suggested domain has no registered expert, routing ends with current expert.

## 6) Teacher fallback behavior

There are two teacher concepts in this repository:

1. Runtime fallback teacher in main system
   - Called by AgentRouter when expert answering fails.
   - Usually runs Qwen3-30B role at TEACHER_URL (default 8004).
   - Returns answer source="teacher" when used.

2. Distillation teacher in Distillation pipeline
   - Used to generate high-quality reasoning traces for training data.
   - Often started on port 8000 in distillation scripts (separate workflow from production runtime).

Fallback order in runtime is explicit:

1. local expert
2. teacher
3. Gemini

## 7) How Gemini is used here

Gemini integration is backup-only in runtime:

- Implemented in knowledge_base.GeminiClient.
- Uses REST endpoint:
  https://generativelanguage.googleapis.com/v1beta/models/gemini-3-flash-preview:generateContent
- Requires GOOGLE_API_KEY in environment.
- Router calls Gemini only when:
  - local expert failed, and
  - teacher failed/unavailable.

It is not used as primary responder in normal healthy local operation.

## 8) RAG-style memory system (agent_memory)

This is retrieval-augmented prompting from historical logs, not vector DB embeddings.

### 8.1 Files and responsibilities

- agent_memory/config.py
  - Reads env controls into MemoryConfig.
- agent_memory/retriever.py
  - Loads JSONL records from User_Data.
  - Infers domain per record.
  - Scores similarity with lexical token overlap.
- agent_memory/policy.py
  - Decides if retrieval should be used via top-score threshold.
- agent_memory/formatter.py
  - Builds compact prompt that includes similar Q/A examples.
- agent_memory/**init**.py
  - Exports helper API.

### 8.2 Retrieval algorithm

- Tokenizer: regex word extraction to lowercase tokens.
- Similarity: F1-style overlap between query tokens and candidate question tokens.
  - precision = overlap / candidate token count
  - recall = overlap / query token count
  - score = 2 _ precision _ recall / (precision + recall)
- Keep candidates in same inferred domain.
- Return top_k highest-score matches.

### 8.3 Prompt augmentation policy

- Use retrieval only if best score >= AGENT_MEMORY_MIN_SIMILARITY.
- Include at most AGENT_MEMORY_MAX_INJECTED_EXAMPLES examples.
- Also enforce AGENT_MEMORY_MAX_EXAMPLES_CHARS total injected-example size limit.
- Skip any retrieved example containing malformed think tags (for example `<think>` without `</think>`).
- Remove think-tag content from injected examples before building the prompt.
- Router records retrieval diagnostics in response/log payload.

## 9) Do we have tool calls in this project?

Short answer: no native LLM function-calling tool framework is implemented in runtime agents.

What exists:

- HTTP API calls between components (gateway -> classifier model server -> expert server).
- External API call to Gemini.
- File-based logging and retrieval.

What does not exist:

- No OpenAI-style function calling schema used by experts.
- No tool registry with executable tools for models.
- No agent action planner that invokes tools like search, calculator, DB query during response generation.

If you want real tool-calling, you would add:

- tool schema definitions,
- model prompt + parser for tool invocation,
- execution layer,
- tool result reinjection loop,
- safety and timeout controls.

## 10) Distillation pipeline (teacher data generation)

Primary file:

- Distillation/rejection_sampling.py

Purpose:

- Generate chain-of-thought style training data for student models using teacher sampling + selection.

Process:

1. Read input JSONL math dataset.
2. For each sample, request N candidate answers from teacher model.
3. Score each candidate using:
   - answer correctness vs ground truth (if available)
   - presence/quality/length of reasoning
   - step markers and math expressions
4. Select best candidate (rejection sampling).
5. Normalize into distilled training format and write output JSONL.
6. Write failed samples separately.
7. Optional clean mode strips metadata and can keep only correct samples.

Teacher management scripts:

- Distillation/teacher.sh
  - Unified command: start, start-bg, status, stop.
  - GPU memory checks and optional wait mode.
- Distillation/rejection.sh
  - Unified command: run, run-bg, status, stop.

Compatibility wrappers in Distillation/discards:

- start_teacher.sh, start_teacher_background.sh, status_teacher.sh, stop_teacher.sh
- start_rejection_sampling.sh, status_rejection_sampling.sh, stop_rejection_sampling.sh
- These forward to unified scripts and preserve old command names.

Other distillation scripts:

- Distillation/monitor_gpu.sh
  - Live GPU memory monitor for teacher readiness.
- Distillation/tests/test_model_load.sh
  - Validates 30B model and llama-cpp load path.
- Distillation/discards/run_distillation.sh and run_distillation.py
  - Older automation wrappers that orchestrate teacher start + wait + sampling.

## 11) Evaluation scripts

### Evaluation/test_classifier_accuracy.py

Purpose:

- Measure classifier domain prediction accuracy against dataset labels.

How it works:

- Sends direct classification prompts to classifier server.
- Normalizes domain variants (for example math -> mathematics).
- Parses noisy JSON output robustly.
- Computes tested/failed/correct/accuracy and writes detailed results JSON.

### Evaluation/test_math_model.py

### Evaluation/test_physics_model.py

Purpose:

- Batch-call respective expert model endpoints on domain datasets.

How it works:

- Reads dataset JSONL messages.
- Calls /v1/chat/completions.
- Stores full responses for later manual/quantitative analysis.
- Writes output JSON with per-sample records and summary counters.

### Evaluation/run_parallel_evaluation.sh

Purpose:

- Convenience launcher to run math and physics evaluations concurrently.

## 12) Tests and demos

### Tests/demo_classifier.py

- Walkthrough demo of two-tier architecture:
  - classifier first route
  - router verification
  - final answering

### Tests/demo_routing.py

- Focused demo of router behavior and hop history.

### Tests/test_fallback.py

- Unit tests for:
  - classifier logging behavior
  - fallback order teacher before Gemini
  - source labeling in logs

### Tests/test_integration_real.py

- Integration checks for:
  - JSONL storage writes
  - optional Gemini connectivity if key exists

## 13) Training scripts

### Training/train_classifier_gguf.py

Purpose:

- Example/experimental script for llama.cpp-based classifier fine-tuning.

Behavior:

- Converts JSONL records into Qwen ChatML text format.
- Builds command for llama.cpp finetune binary with LoRA params.
- Runs training process via subprocess.

Notes:

- Paths are placeholders and Windows-specific by default.
- Treat as template requiring environment-specific edits.

### Training/train_classifier_unsloth.py

Status:

- Fully commented out scaffold.
- Contains a planned Unsloth SFT flow but does not execute.

## 14) Setup and utility scripts

### Setup/setup_mysql.py

Purpose:

- Creates MySQL DB and qa_pairs table.

Current relevance:

- Historical/optional. Main runtime now logs to JSONL through Database class in knowledge_base.py.

### User_Data/reset_training_logs.py

Purpose:

- Reset active JSONL logs after a training cycle.

Modes:

- archive: move current logs into timestamped archive folder.
- purge: delete current logs.

### Setup/fix_glibcxx_error.md

### Setup/install_llama_cpp_cuda.md

Purpose:

- Environment-level setup and troubleshooting docs for CUDA + linker issues.

## 15) Data and logging lifecycle

Runtime-generated data:

- User_Data/agent_responses.jsonl
- User_Data/teacher_responses.jsonl
- User_Data/gemini_responses.jsonl

Each record carries:

- metadata
- input
- classification
- routing
- response
- diagnostics

These logs are used for:

- auditing behavior,
- building training datasets,
- memory retrieval candidates for future requests.

## 16) Configuration summary

Core runtime env vars:

- TEACHER_URL (teacher fallback endpoint)
- GOOGLE_API_KEY (Gemini backup)

Memory env vars:

- AGENT_MEMORY_ENABLED
- AGENT_MEMORY_DOMAINS
- AGENT_MEMORY_TOP_K
- AGENT_MEMORY_MIN_SIMILARITY
- AGENT_MEMORY_MAX_EXAMPLES_CHARS

Optional MySQL setup vars:

- MYSQL_HOST
- MYSQL_PORT
- MYSQL_USER
- MYSQL_PASSWORD
- MYSQL_DB

## 17) Important implementation observations

1. JSON-only prompting exists as prompt discipline, but models can still emit noisy text, so robust parsing is required (already implemented).
2. Router fallback chain is implemented exactly as local expert -> teacher -> Gemini.
3. RAG memory is lexical retrieval over logs, not embedding search.
4. Tool-calling is not implemented as a model action framework in current runtime.
5. setup_mysql.py is not wired into the active logging path; JSONL is the real persistence layer in current code.

## 18) Quick script index

Runtime root:

- api_gateway.py: HTTP gateway entrypoint.
- classifier.py: domain classification + orchestration.
- agent_router.py: verification routing + fallback + retrieval logic.
- knowledge_base.py: source-based JSONL logging + teacher/Gemini clients.
- server_llamacpp.py: model server process.
- start_multi_agents.py: multi-process launcher.
- start_agents.sh: Linux linker-safe launcher wrapper.

Memory package:

- agent_memory/config.py
- agent_memory/retriever.py
- agent_memory/policy.py
- agent_memory/formatter.py
- agent_memory/**init**.py

Distillation:

- Distillation/rejection_sampling.py
- Distillation/rejection.sh
- Distillation/teacher.sh
- Distillation/monitor_gpu.sh
- Distillation/tests/test_model_load.sh
- Distillation/discards/run_distillation.py
- Distillation/discards/run_distillation.sh
- Distillation/discards/start_rejection_sampling.sh
- Distillation/discards/status_rejection_sampling.sh
- Distillation/discards/stop_rejection_sampling.sh
- Distillation/discards/start_teacher.sh
- Distillation/discards/start_teacher_background.sh
- Distillation/discards/status_teacher.sh
- Distillation/discards/stop_teacher.sh

Evaluation:

- Evaluation/test_classifier_accuracy.py
- Evaluation/test_math_model.py
- Evaluation/test_physics_model.py
- Evaluation/run_parallel_evaluation.sh

Tests and demos:

- Tests/demo_classifier.py
- Tests/demo_routing.py
- Tests/test_fallback.py
- Tests/test_integration_real.py

Training and utilities:

- Training/train_classifier_gguf.py
- Training/train_classifier_unsloth.py
- Setup/setup_mysql.py
- User_Data/reset_training_logs.py
