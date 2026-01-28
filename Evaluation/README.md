# Evaluation Scripts

This folder contains testing and evaluation scripts for the Multi-Agent System.

## Available Tests

### 1. Classifier Accuracy Test
**Script**: `test_classifier_accuracy.py`

Tests the fine-tuned classifier against your ground truth dataset to measure routing accuracy.

**Usage**:
```bash
# 1. Make sure the classifier is running
python start_multi_agents.py

# 2. In a new terminal, run the test
cd Evaluation
python test_classifier_accuracy.py
```

**Configuration**:
- `DATASET_PATH`: Path to your test dataset (default: `../router_train_v1.jsonl`)
- `CLASSIFIER_URL`: URL of the classifier server (default: `http://localhost:7999`)

**Output**:
- Console: Real-time progress and final accuracy metrics
- File: `classifier_test_results.json` with detailed results for each sample

**Metrics Reported**:
- Accuracy (%)
- Total samples tested
- Correct/Incorrect predictions
- Failed requests (errors)

### Dataset Format

The test script supports multiple JSONL formats:

```jsonl
{"question": "What is 2+2?", "domain": "mathematics"}
{"question": "...", "routing_json": "{\"domain\": \"physics\"}"}
{"instruction": "...", "output": "{\"domain\": \"programming\"}"}
```

The script will automatically detect which field contains the ground truth domain.

## Coming Soon
- End-to-end system accuracy test
- Agent-specific performance evaluation
- Response quality metrics
