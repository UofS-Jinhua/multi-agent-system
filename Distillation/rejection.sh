#!/bin/bash
# Unified rejection sampling manager for distillation workflows.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

LOG_FILE="${SCRIPT_DIR}/rejection_sampling.log"
PID_FILE="${SCRIPT_DIR}/rejection_sampling.pid"
DEFAULT_OUTPUT_FILE="${SCRIPT_DIR}/math_distilled.jsonl"
DEFAULT_INPUT_FILE="${SCRIPT_DIR}/math_data.jsonl"

print_usage() {
    cat <<EOF
Usage:
  $0 run [args...]              Run rejection sampling in foreground
  $0 run-bg [args...]           Run rejection sampling in background
  $0 status                     Show process status and progress
  $0 stop                       Stop background process
  $0 help                       Show this help

Any extra args after 'run' or 'run-bg' are passed to rejection_sampling.py.
Examples:
  $0 run --n-samples 8 --temperature 0.8
  $0 run-bg --input custom.jsonl --output custom_out.jsonl
EOF
}

activate_venv_if_present() {
    if [[ -f "${PROJECT_DIR}/venv/bin/activate" ]]; then
        # shellcheck disable=SC1091
        source "${PROJECT_DIR}/venv/bin/activate"
    elif [[ -f "${PROJECT_DIR}/../venv/bin/activate" ]]; then
        # shellcheck disable=SC1091
        source "${PROJECT_DIR}/../venv/bin/activate"
    fi
}

cmd_run() {
    cd "$SCRIPT_DIR"
    activate_venv_if_present
    # Replace shell with python so background PID maps to the real worker.
    exec python rejection_sampling.py "$@"
}

cmd_run_bg() {
    if [[ -f "$PID_FILE" ]]; then
        local old_pid
        old_pid=$(cat "$PID_FILE")
        if ps -p "$old_pid" > /dev/null 2>&1; then
            echo "ERROR: Rejection sampling is already running (PID: $old_pid)"
            echo "To stop it: $0 stop"
            echo "Or manually: kill $old_pid"
            return 1
        fi
        rm -f "$PID_FILE"
    fi

    echo "========================================"
    echo " Background Rejection Sampling"
    echo "========================================"
    echo "This will:"
    echo "  1. Run rejection sampling in background"
    echo "  2. Process math problems with teacher model"
    echo "  3. Generate distilled dataset with reasoning"
    echo ""
    echo "Log file: $LOG_FILE"
    echo "PID file: $PID_FILE"
    echo ""

    nohup "$0" run "$@" > "$LOG_FILE" 2>&1 &
    local sampling_pid=$!

    echo "$sampling_pid" > "$PID_FILE"

    echo "Started rejection sampling (PID: $sampling_pid)"
    echo ""
    echo "Commands:"
    echo "  Monitor progress:  tail -f $LOG_FILE"
    echo "  Check status:      $0 status"
    echo "  Stop process:      $0 stop"
    echo ""
    echo "The process will run until all samples are completed."
}

cmd_status() {
    echo "========================================"
    echo " Rejection Sampling Status"
    echo "========================================"

    if [[ -f "$PID_FILE" ]]; then
        local pid
        pid=$(cat "$PID_FILE")

        if ps -p "$pid" > /dev/null 2>&1; then
            echo "Status:    RUNNING"
            echo "PID:       $pid"
            echo "Runtime:   $(ps -p "$pid" -o etime= | xargs)"
            echo ""
        else
            echo "Status:    NOT RUNNING (stale PID file)"
            rm -f "$PID_FILE"
            echo ""
        fi
    else
        echo "Status:    NOT RUNNING"
        echo ""

        local orphans
        orphans=$(pgrep -f "rejection_sampling.py" || true)
        if [[ -n "$orphans" ]]; then
            echo "Warning: Found orphaned process(es): $orphans"
            echo "To kill: $0 stop"
            echo ""
        fi
    fi

    if [[ -f "$DEFAULT_INPUT_FILE" ]]; then
        local total
        total=$(wc -l < "$DEFAULT_INPUT_FILE")
        echo "Total samples:     $total"
    fi

    if [[ -f "$DEFAULT_OUTPUT_FILE" ]]; then
        local completed
        completed=$(wc -l < "$DEFAULT_OUTPUT_FILE")
        echo "Completed:         $completed"

        if [[ -f "$DEFAULT_INPUT_FILE" ]]; then
            local percentage
            percentage=$(awk "BEGIN {printf \"%.1f\", ($completed/$total)*100}")
            echo "Progress:          ${percentage}%"
        fi

        echo ""
        echo "Recent samples (last 5):"
        tail -5 "$DEFAULT_OUTPUT_FILE" | jq -r '"\(.messages[0].content[:60])... | score=\(._meta.score) | correct=\(._meta.answer_correct) | think_len=\(._meta.thinking_length)"' 2>/dev/null || echo "(parsing error)"
    else
        echo "Completed:         0 (no output file yet)"
    fi

    echo ""
    echo "========================================"
    echo ""
    echo "Commands:"
    echo "  Run foreground:   $0 run"
    echo "  Run background:   $0 run-bg"
    echo "  Stop:             $0 stop"
    echo "  View log:         tail -f $LOG_FILE"
}

cmd_stop() {
    local matched_pids

    # Helper: find rejection worker processes spawned from this folder.
    matched_pids() {
        pgrep -f "${SCRIPT_DIR}/rejection_sampling.py|rejection_sampling.py" || true
    }

    if [[ ! -f "$PID_FILE" ]]; then
        echo "No PID file found. Rejection sampling may not be running."
        echo "Checking for python rejection_sampling.py processes..."

        local pids
        pids=$(matched_pids)
        if [[ -n "$pids" ]]; then
            echo "Found process(es): $pids"
            echo -n "Kill these processes? [y/N] "
            read -r reply
            if [[ "$reply" =~ ^[Yy]$ ]]; then
                echo "$pids" | xargs kill -TERM
                sleep 2
                # Force kill if any workers survived.
                pids=$(matched_pids)
                if [[ -n "$pids" ]]; then
                    echo "$pids" | xargs kill -9
                fi
                echo "Processes killed. Progress saved to math_distilled.jsonl"
            fi
        else
            echo "No rejection sampling processes found."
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

    echo "Stopping rejection sampling (PID: $pid)..."
    echo "Progress will be saved to math_distilled.jsonl"

    # Try process-group kill first in case there are helper children.
    kill -TERM -- -"$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true

    for _ in {1..15}; do
        if ! ps -p "$pid" > /dev/null 2>&1; then
            echo "Process stopped gracefully."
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

    # Final cleanup: make sure no rejection workers remain.
    local leftovers
    leftovers=$(matched_pids)
    if [[ -n "$leftovers" ]]; then
        echo "Found leftover worker process(es): $leftovers"
        echo "$leftovers" | xargs kill -9 2>/dev/null || true
        sleep 1
    fi

    if ! ps -p "$pid" > /dev/null 2>&1; then
        echo "Process killed."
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
        run|foreground|fg) cmd_run "$@" ;;
        run-bg|background|bg) cmd_run_bg "$@" ;;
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
