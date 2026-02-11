#!/bin/bash
# Test if llama-cpp-python can load the 30B model

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
MODEL="${PROJECT_DIR}/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"

# --- Fix library paths (same as start_agents.sh) ---
# Prioritize system libraries over anaconda
export LD_LIBRARY_PATH=/usr/local/cuda-12.5/lib64:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

# Filter out anaconda paths
if [[ "$LD_LIBRARY_PATH" == *"anaconda"* ]]; then
    NEW_PATH=""
    IFS=':' read -ra PATHS <<< "$LD_LIBRARY_PATH"
    for path in "${PATHS[@]}"; do
        if [[ "$path" != *"anaconda"* ]] && [[ -n "$path" ]]; then
            if [[ -z "$NEW_PATH" ]]; then
                NEW_PATH="$path"
            else
                NEW_PATH="$NEW_PATH:$path"
            fi
        fi
    done
    export LD_LIBRARY_PATH="$NEW_PATH"
fi

# Preload system libstdc++ to override anaconda's old version (GLIBCXX_3.4.30)
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6:$LD_PRELOAD

# --- Select GPU with enough free memory ---
MIN_FREE_GB=5  # Test only needs ~5GB (loading 10 layers)
echo "Selecting GPU with at least ${MIN_FREE_GB}GB free..."

GPU_INFO=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null)
SELECTED_GPU=""
MIN_FREE_MB=$((MIN_FREE_GB * 1024))

while IFS=, read -r idx free; do
    idx=$(echo $idx | xargs)
    free=$(echo $free | xargs)
    free_gb=$(awk "BEGIN {printf \"%.1f\", $free/1024}")
    
    if (( $(echo "$free > $MIN_FREE_MB" | bc -l) )); then
        SELECTED_GPU=$idx
        echo "  ✓ Using GPU $idx (${free_gb}GB free)"
        break
    fi
done <<< "$GPU_INFO"

if [[ -z "$SELECTED_GPU" ]]; then
    echo "  ✗ No GPU has ${MIN_FREE_GB}GB free. All GPUs are occupied."
    echo ""
    nvidia-smi --query-gpu=index,memory.used,memory.free --format=table
    echo ""
    echo "Wait for a GPU to become available, then try again."
    exit 1
fi

export CUDA_VISIBLE_DEVICES="$SELECTED_GPU"
echo ""

cd "$PROJECT_DIR"

# Activate venv if exists
if [[ -f "${PROJECT_DIR}/venv/bin/activate" ]]; then
    echo "Activating virtual environment: ${PROJECT_DIR}/venv"
    source "${PROJECT_DIR}/venv/bin/activate"
    echo "Python: $(which python)"
    echo ""
elif [[ -f "${PROJECT_DIR}/../venv/bin/activate" ]]; then
    echo "Activating virtual environment: ${PROJECT_DIR}/../venv"
    source "${PROJECT_DIR}/../venv/bin/activate"
    echo "Python: $(which python)"
    echo ""
else
    echo "WARNING: No venv found, using system Python"
    echo "Python: $(which python)"
    echo ""
fi

echo "========================================"
echo " Testing Model Load"
echo "========================================"
echo "Model: $MODEL"
echo ""

# Check llama-cpp-python
echo "1. Checking llama-cpp-python installation..."
python -c "import llama_cpp; print('   ✓ llama-cpp-python version:', llama_cpp.__version__)" || {
    echo "   ✗ llama-cpp-python not found!"
    echo ""
    echo "Install with:"
    echo "  pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu125"
    exit 1
}

echo ""
echo "2. Checking model file..."
if [[ ! -f "$MODEL" ]]; then
    echo "   ✗ Model file not found: $MODEL"
    exit 1
fi

SIZE=$(du -h "$MODEL" | cut -f1)
echo "   ✓ Model file exists ($SIZE)"

echo ""
echo "3. Testing model load (this may take 2-5 minutes)..."
echo "   Loading with verbose output..."
echo ""

python << PYEOF
import sys
import traceback
from llama_cpp import Llama

model_path = "${MODEL}"
print(f"   Loading: {model_path}")
print()

try:
    llm = Llama(
        model_path=model_path,
        n_ctx=512,          # Small context for testing
        n_gpu_layers=10,    # Only load a few layers for quick test
        verbose=True
    )
    print()
    print("   ✓ Model loaded successfully!")
    print(f"   ✓ Vocab size: {llm.n_vocab()}")
    print(f"   ✓ Context size: {llm.n_ctx()}")
    
except Exception as e:
    print()
    print("   ✗ FAILED TO LOAD MODEL")
    print()
    print("Error details:")
    traceback.print_exc()
    sys.exit(1)
PYEOF

echo ""
echo "========================================"
echo " Test Complete!"
echo "========================================"
echo "The model can be loaded successfully."
echo "You can now start the server with:"
echo "  ./start_teacher_background.sh"
