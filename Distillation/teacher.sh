#!/bin/bash
# Unified teacher server manager for distillation workflows.
# Replaces start/status/stop/background scripts with one entrypoint.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

LOG_FILE="${SCRIPT_DIR}/teacher_server.log"
PID_FILE="${SCRIPT_DIR}/teacher_server.pid"

DEFAULT_MODEL="${PROJECT_DIR}/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
DEFAULT_PORT=8000
DEFAULT_HOST="0.0.0.0"
MIN_FREE_GB=20
CHECK_INTERVAL=60

print_usage() {
    cat <<EOF
Usage:
  $0 start [options]         Start teacher server in foreground
  $0 start-bg [options]      Start teacher server in background (waits for GPU)
  $0 status [--port PORT]    Show launcher/server status
  $0 stop                    Stop background launcher
  $0 help                    Show this help

Options for 'start' and 'start-bg':
  --model PATH   Model path (default: 30B model)
  --port PORT    Server port (default: 8000)
  --host HOST    Server host (default: 0.0.0.0)
  --gpu GPU_ID   Use specific GPU (example: 0)
  --wait         Wait until GPU becomes available
EOF
}

set_runtime_env() {
    # Prioritize system libraries over anaconda and preload modern libstdc++.
    export LD_LIBRARY_PATH=/usr/local/cuda-12.5/lib64:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}

    if [[ "$LD_LIBRARY_PATH" == *"anaconda"* ]]; then
        local new_path=""
        IFS=':' read -ra paths <<< "$LD_LIBRARY_PATH"
        for path in "${paths[@]}"; do
            if [[ "$path" != *"anaconda"* ]] && [[ -n "$path" ]]; then
                if [[ -z "$new_path" ]]; then
                    new_path="$path"
                else
                    new_path="$new_path:$path"
                fi
            fi
        done
        export LD_LIBRARY_PATH="$new_path"
    fi

    export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6:${LD_PRELOAD:-}
}

check_gpu_availability() {
    local gpu_info min_free_mb

    echo "Checking GPU availability..."
    echo ""

    gpu_info=$(nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv,noheader,nounits 2>/dev/null || echo "")
    if [[ -z "$gpu_info" ]]; then
        echo "ERROR: Could not query GPU status. Is nvidia-smi available?"
        return 1
    fi

    printf "%-5s %-15s %-15s %-10s\n" "GPU" "Free Memory" "Total Memory" "Status"
    printf "%-5s %-15s %-15s %-10s\n" "---" "-----------" "------------" "------"

    AVAILABLE_GPU=""
    min_free_mb=$((MIN_FREE_GB * 1024))

    while IFS=, read -r idx free total; do
        idx=$(echo "$idx" | xargs)
        free=$(echo "$free" | xargs)
        total=$(echo "$total" | xargs)

        local free_gb total_gb status
        free_gb=$(awk "BEGIN {printf \"%.1f\", $free/1024}")
        total_gb=$(awk "BEGIN {printf \"%.1f\", $total/1024}")

        if [[ "$free" -gt "$min_free_mb" ]]; then
            status="READY"
            if [[ -z "$AVAILABLE_GPU" ]]; then
                AVAILABLE_GPU="$idx"
            fi
        else
            status="FULL"
        fi

        printf "%-5s %-15s %-15s %-10s\n" "$idx" "${free_gb}GB" "${total_gb}GB" "$status"
    done <<< "$gpu_info"

    echo ""
    [[ -n "$AVAILABLE_GPU" ]]
}

activate_venv_if_present() {
    if [[ -f "${PROJECT_DIR}/venv/bin/activate" ]]; then
        echo "Activating virtual environment..."
        # shellcheck disable=SC1091
        source "${PROJECT_DIR}/venv/bin/activate"
    elif [[ -f "${PROJECT_DIR}/../venv/bin/activate" ]]; then
        echo "Activating virtual environment (parent dir)..."
        # shellcheck disable=SC1091
        source "${PROJECT_DIR}/../venv/bin/activate"
    fi
}

cmd_start() {
    local model="$DEFAULT_MODEL"
    local port="$DEFAULT_PORT"
    local host="$DEFAULT_HOST"
    local gpu=""
    local wait_for_gpu=false

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --model) model="$2"; shift 2 ;;
            --port)  port="$2"; shift 2 ;;
            --host)  host="$2"; shift 2 ;;
            --gpu)   gpu="$2"; shift 2 ;;
            --wait)  wait_for_gpu=true; shift ;;
            --help)  print_usage; exit 0 ;;
            *) echo "Unknown arg: $1"; print_usage; exit 1 ;;
        esac
    done

    echo "=========================================="
    echo " Teacher Model Server (Distillation)"
    echo "=========================================="
    echo "Model:  $model"
    echo "Port:   $port"
    echo "Host:   $host"
    echo "Minimum free GPU memory: ${MIN_FREE_GB}GB"
    echo ""

    if [[ ! -f "$model" ]]; then
        echo "ERROR: Model file not found: $model"
        exit 1
    fi

    set_runtime_env

    if [[ -n "$gpu" ]]; then
        echo "Using specified GPU: $gpu"
        export CUDA_VISIBLE_DEVICES="$gpu"
    else
        if ! check_gpu_availability; then
            if [[ "$wait_for_gpu" == true ]]; then
                echo "No GPU available (need ${MIN_FREE_GB}GB free). Waiting..."
                echo "Press Ctrl+C to cancel."
                echo ""
                while true; do
                    sleep "$CHECK_INTERVAL"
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
                echo "  1. Wait for a GPU: $0 start --wait"
                echo "  2. Use specific GPU: $0 start --gpu <id>"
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
    echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-}"
    echo "=========================================="
    echo ""

    cd "$PROJECT_DIR"
    activate_venv_if_present

    # Replace shell with python so PID tracking targets the real server process.
    exec python server_llamacpp.py --model "$model" --port "$port" --host "$host"
}

cmd_start_bg() {
    if [[ -f "$PID_FILE" ]]; then
        local old_pid
        old_pid=$(cat "$PID_FILE")
        if ps -p "$old_pid" > /dev/null 2>&1; then
            echo "ERROR: Teacher launcher is already running (PID: $old_pid)"
            echo "To stop it: $0 stop"
            exit 1
        fi
        rm -f "$PID_FILE"
    fi

    echo "========================================"
    echo " Background Teacher Server Launcher"
    echo "========================================"
    echo "This will:"
    echo "  1. Monitor GPU availability (need 20GB+ free)"
    echo "  2. Auto-start server when GPU is ready"
    echo "  3. Run in background"
    echo ""
    echo "Log file: $LOG_FILE"
    echo "PID file: $PID_FILE"
    echo ""

    nohup "$0" start --wait "$@" > "$LOG_FILE" 2>&1 &
    local server_pid=$!

    echo "$server_pid" > "$PID_FILE"

    echo "Started background launcher (PID: $server_pid)"
    echo ""
    echo "Commands:"
    echo "  Monitor progress:  tail -f $LOG_FILE"
    echo "  Check status:      $0 status"
    echo "  Stop server:       $0 stop"
    echo ""
}

cmd_status() {
    local port="$DEFAULT_PORT"

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --port) port="$2"; shift 2 ;;
            --help) print_usage; exit 0 ;;
            *) echo "Unknown arg for status: $1"; print_usage; exit 1 ;;
        esac
    done

    echo "========================================"
    echo " Teacher Server Status"
    echo "========================================"

    if [[ -f "$PID_FILE" ]]; then
        local pid
        pid=$(cat "$PID_FILE")

        if ps -p "$pid" > /dev/null 2>&1; then
            echo "Status:    RUNNING"
            echo "PID:       $pid"
            echo "Uptime:    $(ps -p "$pid" -o etime= | xargs)"
            echo ""

            if curl -s "http://localhost:${port}/health" > /dev/null 2>&1; then
                echo "Server:    Responding at http://localhost:${port}"
            else
                echo "Server:    Waiting for GPU or starting up..."
            fi

            echo ""
            echo "Last 10 log lines:"
            echo "----------------------------------------"
            tail -10 "$LOG_FILE" 2>/dev/null || echo "(no log yet)"
        else
            echo "Status:    NOT RUNNING (stale PID file)"
            rm -f "$PID_FILE"
        fi
    else
        echo "Status:    NOT RUNNING"

        local orphans
        orphans=$(pgrep -f "server_llamacpp.py.*30B" || true)
        if [[ -n "$orphans" ]]; then
            echo ""
            echo "Warning: Found orphaned server process(es): $orphans"
            echo "To kill: $0 stop"
        fi
    fi

    echo "========================================"
}

cmd_stop() {
    local matched_pids

    # Helper: find teacher model server workers.
    matched_pids() {
        pgrep -f "server_llamacpp.py.*Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf|server_llamacpp.py.*30B" || true
    }

    if [[ ! -f "$PID_FILE" ]]; then
        echo "No PID file found. Server may not be running."
        echo "Checking for python server_llamacpp.py processes..."

        local pids
        pids=$(matched_pids)
        if [[ -n "$pids" ]]; then
            echo "Found server process(es): $pids"
            echo -n "Kill these processes? [y/N] "
            read -r reply
            if [[ "$reply" =~ ^[Yy]$ ]]; then
                echo "$pids" | xargs kill -TERM
                sleep 2
                pids=$(matched_pids)
                if [[ -n "$pids" ]]; then
                    echo "$pids" | xargs kill -9
                fi
                echo "Processes killed."
            fi
        else
            echo "No server processes found."
        fi
        return 0
    fi

    local pid
    pid=$(cat "$PID_FILE")

    if ! ps -p "$pid" > /dev/null 2>&1; then
        echo "Process $pid is not running (stale PID file)."
        rm -f "$PID_FILE"
        return 0
    fi

    echo "Stopping teacher server launcher/worker (PID: $pid)..."
    # Try process-group kill first in case helper children were spawned.
    kill -TERM -- -"$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true

    for _ in {1..10}; do
        if ! ps -p "$pid" > /dev/null 2>&1; then
            echo "Server stopped gracefully."
            break
        fi
        sleep 1
    done

    if ps -p "$pid" > /dev/null 2>&1; then
        echo "Forcing kill..."
        kill -9 -- -"$pid" 2>/dev/null || true
        kill -9 "$pid" 2>/dev/null || true
        sleep 1
    fi

    # Final cleanup: ensure no 30B teacher server remains.
    local leftovers
    leftovers=$(matched_pids)
    if [[ -n "$leftovers" ]]; then
        echo "Found leftover teacher process(es): $leftovers"
        echo "$leftovers" | xargs kill -9 2>/dev/null || true
        sleep 1
    fi

    if ! ps -p "$pid" > /dev/null 2>&1; then
        echo "Server killed."
        rm -f "$PID_FILE"
        return 0
    else
        echo "ERROR: Could not kill process $pid"
        return 1
    fi
}

main() {
    local cmd="${1:-help}"
    if [[ $# -gt 0 ]]; then
        shift
    fi

    case "$cmd" in
        start) cmd_start "$@" ;;
        start-bg|background) cmd_start_bg "$@" ;;
        status) cmd_status "$@" ;;
        stop) cmd_stop "$@" ;;
        help|--help|-h) print_usage ;;
        *)
            echo "Unknown command: $cmd"
            print_usage
            exit 1
            ;;
    esac
}

main "$@"
