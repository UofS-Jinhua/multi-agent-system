# Reasoning Distillation via Rejection Sampling

Distill chain-of-thought reasoning from the **Qwen3-30B** teacher model into training data for the smaller **Qwen3-8B** student model.

## How It Works

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│  math_data.jsonl │────▶│ rejection_sampling│────▶│ math_distilled.jsonl│
│  (5000 problems) │     │  (30B teacher)    │     │ (with <think> CoT)  │
└─────────────────┘     └──────────────────┘     └─────────────────────┘
```

1. For each math question, the 30B teacher generates **N candidate responses** (default: 4) with `<think>...</think>` reasoning traces.
2. Each candidate is **scored** based on:
   - Correctness (does the final answer match ground truth?)
   - Presence and quality of reasoning in `<think>` block
   - Step count, mathematical expressions, reasoning depth
3. The **best candidate** is selected (rejection sampling).
4. The output dataset preserves the reasoning trace for SFT on the 8B model.

## Quick Start

### Automated Pipeline (Recommended)

The easiest way to run distillation is to use the automated pipeline script, which handles everything for you:

```bash
cd Distillation/

# Run with defaults (starts teacher, waits for load, runs sampling):
./run_distillation.sh

# Or use the Python version:
python run_distillation.py

# Custom sampling parameters:
./run_distillation.sh --n-samples 8 --temperature 0.8

# Stop teacher server automatically when done:
./run_distillation.sh --stop-after

# Custom input/output files:
./run_distillation.sh --input custom_data.jsonl --output custom_output.jsonl
```

**What the automated script does:**

1. ✅ Checks if teacher server is already running
2. ✅ Starts teacher server in background (if needed)
3. ✅ Waits for model to fully load and respond
4. ✅ Runs rejection sampling with your parameters
5. ✅ Optionally stops the server when done

### Manual Pipeline

If you prefer step-by-step control:

#### Step 1: Check GPU Availability

The 30B model needs **~20GB free GPU memory**. Check which GPUs are available:

```bash
cd Distillation/

# One-time check
nvidia-smi

# Continuous monitoring (refreshes every 5s)
./monitor_gpu.sh
```

#### Step 2: Start the Teacher Model Server

```bash
# Auto-detect available GPU (recommended)
./teacher.sh start

# Or specify a GPU manually
./teacher.sh start --gpu 0

# Wait until a GPU becomes available
./teacher.sh start --wait

# Custom port
./teacher.sh start --port 8001

# Background launcher (auto-waits for GPU)
./teacher.sh start-bg
```

The script automatically:

- Checks GPU memory availability (needs 20GB+ free)
- Fixes library path issues (GLIBCXX conflicts)
- Selects the first available GPU

### Step 3: Run Rejection Sampling

```bash
cd Distillation/

# Run in foreground (default: 4 samples per question, resume-enabled)
./rejection.sh run

# Run in background
./rejection.sh run-bg

# Check status
./rejection.sh status

# Stop background process
./rejection.sh stop

# Custom settings:
./rejection.sh run \
    --n-samples 8 \
    --temperature 0.8 \
    --max-tokens 2048 \
    --teacher-url http://localhost:8000
```

### Step 4: Clean the Dataset (Optional)

Keep only samples where the teacher got the correct answer:

```bash
python rejection_sampling.py \
    --clean \
    --input math_distilled.jsonl \
    --output math_distilled_clean.jsonl
```

Or keep all samples (including wrong answers with good reasoning):

```bash
python rejection_sampling.py \
    --clean --keep-all \
    --input math_distilled.jsonl \
    --output math_distilled_all.jsonl
```

### Step 5: Fine-tune the 8B Student Model

Use the distilled dataset with your existing training pipeline:

```bash
cd ../../agent_train/Training/
# Update DATA_PATH in train_math.py to point to the distilled data
python train_math.py
```

## Output Format

Each line in `math_distilled.jsonl`:

```json
{
  "messages": [
    { "role": "user", "content": "Natalia sold clips to 48 of her friends..." },
    {
      "role": "assistant",
      "content": "<think>\nLet me break this down step by step...\n</think>\n\nNatalia sold 48/2 = 24 clips in May...\n#### 72"
    }
  ],
  "_meta": {
    "score": 16.5,
    "answer_correct": true,
    "predicted_answer": "72",
    "ground_truth": "72",
    "thinking_length": 245,
    "step_count": 4,
    "n_candidates": 4
  }
}
```

The `_meta` field is removed during the `--clean` step before training.

## CLI Reference

| Flag                 | Default                 | Description                      |
| -------------------- | ----------------------- | -------------------------------- |
| `--input`            | `math_data.jsonl`       | Input dataset path               |
| `--output`           | `math_distilled.jsonl`  | Output distilled dataset path    |
| `--teacher-url`      | `http://localhost:8000` | Teacher model server URL         |
| `--n-samples`        | `4`                     | Candidates per question          |
| `--temperature`      | `0.7`                   | Sampling temperature             |
| `--max-tokens`       | `2048`                  | Max response tokens              |
| `--no-resume`        | off                     | Disable resume from checkpoint   |
| `--no-verify`        | off                     | Skip answer verification         |
| `--checkpoint-every` | `50`                    | Flush to disk interval           |
| `--clean`            | off                     | Post-process mode                |
| `--keep-all`         | off                     | Keep wrong answers when cleaning |

## Files

| File                           | Description                                                     |
| ------------------------------ | --------------------------------------------------------------- |
| `rejection_sampling.py`        | Main rejection sampling pipeline                                |
| `run_distillation.sh`          | **Automated pipeline** (bash version)                           |
| `run_distillation.py`          | **Automated pipeline** (Python version)                         |
| `rejection.sh`                 | Unified rejection manager (`run`, `run-bg`, `status`, `stop`)   |
| `start_rejection_sampling.sh`  | Compatibility wrapper for `./rejection.sh run-bg`               |
| `status_rejection_sampling.sh` | Compatibility wrapper for `./rejection.sh status`               |
| `stop_rejection_sampling.sh`   | Compatibility wrapper for `./rejection.sh stop`                 |
| `teacher.sh`                   | Unified teacher manager (`start`, `start-bg`, `status`, `stop`) |
| `start_teacher.sh`             | Compatibility wrapper for `./teacher.sh start`                  |
| `start_teacher_background.sh`  | Compatibility wrapper for `./teacher.sh start-bg`               |
| `stop_teacher.sh`              | Compatibility wrapper for `./teacher.sh stop`                   |
| `status_teacher.sh`            | Compatibility wrapper for `./teacher.sh status`                 |
| `monitor_gpu.sh`               | Real-time GPU availability monitor                              |
| `math_data.jsonl`              | Input: raw math problems (from GSM8K)                           |
| `math_distilled.jsonl`         | Output: problems with teacher reasoning                         |
| `math_failed.jsonl`            | Samples that failed all candidates                              |
