#!/bin/bash
# Start the 30B teacher model server for rejection sampling / distillation
# Fixes GLIBCXX version conflicts with anaconda on university servers

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Defaults
MODEL="${PROJECT_DIR}/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
PORT=8000
HOST="0.0.0.0"
GPU=""
MIN_FREE_GB=20  # Minimum free GPU memory required (30B Q4 model needs ~18-20GB)
WAIT=false
CHECK_INTERVAL=60  # seconds

# Allow overrides via args
while [[ $# -gt 0 ]]; do
    case $1 in
        --model) MODEL="$2"; shift 2 ;;
        --port)  PORT="$2";  shift 2 ;;
        --host)  HOST="$2";  shift 2 ;;
        --gpu)   GPU="$2";   shift 2 ;;
        --wait)  WAIT=true;  shift ;;
        --help)
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  --model PATH   Model path (default: 30B model)"
            echo "  --port PORT    Server port (default: 8000)"
            echo "  --host HOST    Server host (default: 0.0.0.0)"
            echo "  --gpu GPU_ID   Use specific GPU (e.g., 0,1,2)"
            echo "  --wait         Wait until GPU becomes available"
            echo "  --help         Show this help"
            exit 0
            ;;
        *) echo "Unknown arg: $1 (use --help for usage)"; exit 1 ;;
    esac
done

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

# --- GPU Availability Check ---
check_gpu_availability() {
    echo "Checking GPU availability..."
    echo ""
    
    # Get GPU info: index, memory.free (MB), memory.total (MB)
    GPU_INFO=$(nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv,noheader,nounits 2>/dev/null || echo "")
    
    if [[ -z "$GPU_INFO" ]]; then
        echo "ERROR: Could not query GPU status. Is nvidia-smi available?"
        return 1
    fi
    
    printf "%-5s %-15s %-15s %-10s\n" "GPU" "Free Memory" "Total Memory" "Status"
    printf "%-5s %-15s %-15s %-10s\n" "---" "-----------" "------------" "------"
    
    AVAILABLE_GPU=""
    MIN_FREE_MB=$((MIN_FREE_GB * 1024))
    
    while IFS=, read -r idx free total; do
        idx=$(echo $idx | xargs)
        free=$(echo $free | xargs)
        total=$(echo $total | xargs)
        free_gb=$(awk "BEGIN {printf \"%.1f\", $free/1024}")
        total_gb=$(awk "BEGIN {printf \"%.1f\", $total/1024}")
        
        if (( $(echo "$free > $MIN_FREE_MB" | bc -l) )); then
            status="✓ Available"
            if [[ -z "$AVAILABLE_GPU" ]]; then
                AVAILABLE_GPU=$idx
            fi
        else
            status="✗ Full"
        fi
        
        printf "%-5s %-15s %-15s %-10s\n" "$idx" "${free_gb}GB" "${total_gb}GB" "$status"
    done <<< "$GPU_INFO"
    
    echo ""
    
    if [[ -n "$AVAILABLE_GPU" ]]; then
        return 0
    else
        return 1
    fi
}

# --- Main Logic ---
echo "=========================================="
echo " Teacher Model Server (Distillation)"
echo "=========================================="
echo "Model:  $MODEL"
echo "Port:   $PORT"
echo "Host:   $HOST"
echo "Minimum free GPU memory: ${MIN_FREE_GB}GB"
echo ""

if [[ ! -f "$MODEL" ]]; then
    echo "ERROR: Model file not found: $MODEL"
    exit 1
fi

# If GPU specified, use it directly
if [[ -n "$GPU" ]]; then
    echo "Using specified GPU: $GPU"
    export CUDA_VISIBLE_DEVICES="$GPU"
else
    # Auto-detect available GPU
    if ! check_gpu_availability; then
        if [[ "$WAIT" == true ]]; then
            echo "No GPU available (need ${MIN_FREE_GB}GB free). Waiting..."
            echo "Press Ctrl+C to cancel."
            echo ""
            while true; do
                sleep $CHECK_INTERVAL
                echo "[$(date +%H:%M:%S)] Checking again..."
                if check_gpu_availability; then
                    echo "GPU $AVAILABLE_GPU became available!"
                    export CUDA_VISIBLE_DEVICES="$AVAILABLE_GPU"
                    break
                fi
            done
        else
            echo "ERROR: No GPU has enough free memory (need ${MIN_FREE_GB}GB)."
            echo ""
            echo "Options:"
            echo "  1. Wait for a GPU: $0 --wait"
            echo "  2. Use specific GPU: $0 --gpu <id>"
            echo "  3. Kill other processes: pkill -u \$USER python"
            exit 1
        fi
    else
        echo "Auto-selected GPU: $AVAILABLE_GPU"
        export CUDA_VISIBLE_DEVICES="$AVAILABLE_GPU"
    fi
fi

echo ""
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
echo "LD_PRELOAD:      $LD_PRELOAD"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "=========================================="
echo ""

cd "$PROJECT_DIR"

# Activate virtual environment if it exists
if [[ -f "${PROJECT_DIR}/venv/bin/activate" ]]; then
    echo "Activating virtual environment..."
    source "${PROJECT_DIR}/venv/bin/activate"
elif [[ -f "${PROJECT_DIR}/../venv/bin/activate" ]]; then
    echo "Activating virtual environment (parent dir)..."
    source "${PROJECT_DIR}/../venv/bin/activate"
fi

# Run server
python server_llamacpp.py --model "$MODEL" --port "$PORT" --host "$HOST"
