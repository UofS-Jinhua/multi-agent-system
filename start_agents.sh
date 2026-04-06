#!/bin/bash
# Unified multi-agent launcher manager.
# Supports foreground/background start, status checks, and stop.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"

LOG_FILE="${SCRIPT_DIR}/start_agents.log"
PID_FILE="${SCRIPT_DIR}/start_agents.pid"
DEFAULT_PORT=8080

find_launcher_pids() {
    pgrep -f "[p]ython .*start_multi_agents.py" || true
}

find_gateway_pids() {
    pgrep -f "[p]ython .*api_gateway.py" || true
}

is_port_listening() {
    local port="$1"

    if command -v ss > /dev/null 2>&1; then
        ss -ltn "sport = :${port}" | awk 'NR>1 {print $0}' | grep -q .
        return $?
    fi

    if command -v lsof > /dev/null 2>&1; then
        lsof -iTCP:"$port" -sTCP:LISTEN -t > /dev/null 2>&1
        return $?
    fi

    return 1
}

ensure_not_already_running() {
    local launcher_pids gateway_pids
    local used_ports=()
    local check_ports=("$DEFAULT_PORT" 7999 8000 8002 8004)

    launcher_pids=$(find_launcher_pids)
    gateway_pids=$(find_gateway_pids)

    for port in "${check_ports[@]}"; do
        if is_port_listening "$port"; then
            used_ports+=("$port")
        fi
    done

    if [[ -n "$launcher_pids" || -n "$gateway_pids" || ${#used_ports[@]} -gt 0 ]]; then
        echo "ERROR: Existing multi-agent runtime detected."

        if [[ -n "$launcher_pids" ]]; then
            echo "  Launcher PID(s): $launcher_pids"
        fi

        if [[ -n "$gateway_pids" ]]; then
            echo "  Gateway PID(s):  $gateway_pids"
        fi

        if [[ ${#used_ports[@]} -gt 0 ]]; then
            echo "  Busy port(s):    ${used_ports[*]}"
        fi

        echo ""
        echo "Stop existing runtime first: $0 stop"
        echo "Then verify with:            $0 status"
        return 1
    fi

    return 0
}

print_usage() {
    cat <<EOF
Usage:
  $0 start [args...]          Start multi-agent launcher in foreground
  $0 start-bg [args...]       Start multi-agent launcher in background
  $0 status [--port PORT]     Show launcher status and gateway health
  $0 stop                     Stop background launcher
  $0 help                     Show this help

Notes:
  - Any [args...] after start/start-bg are forwarded to start_multi_agents.py
  - Running with no command defaults to: start
EOF
}

set_runtime_env() {
    # Prioritize system libraries over anaconda to avoid GLIBCXX conflicts.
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

    # Preload system libstdc++ so newer GLIBCXX symbols are used.
    export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6:${LD_PRELOAD:-}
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

cmd_start() {
    if ! ensure_not_already_running; then
        exit 1
    fi

    set_runtime_env

    echo "Using LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
    echo "Using LD_PRELOAD: $LD_PRELOAD"
    echo ""

    cd "$PROJECT_DIR"
    activate_venv_if_present

    # Replace shell with python so PID tracking can target this process directly.
    exec python start_multi_agents.py "$@"
}

cmd_start_bg() {
    if ! ensure_not_already_running; then
        exit 1
    fi

    if [[ -f "$PID_FILE" ]]; then
        local old_pid
        old_pid=$(cat "$PID_FILE")
        if ps -p "$old_pid" > /dev/null 2>&1; then
            echo "ERROR: Background launcher is already running (PID: $old_pid)"
            echo "To stop it: $0 stop"
            exit 1
        fi
        rm -f "$PID_FILE"
    fi

    echo "========================================"
    echo " Background Multi-Agent Launcher"
    echo "========================================"
    echo "Log file: $LOG_FILE"
    echo "PID file: $PID_FILE"
    echo ""

    if command -v setsid > /dev/null 2>&1; then
        nohup setsid "$0" start "$@" > "$LOG_FILE" 2>&1 < /dev/null &
    else
        nohup "$0" start "$@" > "$LOG_FILE" 2>&1 < /dev/null &
    fi

    local launcher_pid=$!
    echo "$launcher_pid" > "$PID_FILE"

    sleep 1
    if ! ps -p "$launcher_pid" > /dev/null 2>&1; then
        echo "ERROR: Failed to start background launcher."
        echo "Recent log output:"
        tail -20 "$LOG_FILE" 2>/dev/null || echo "(no log yet)"
        rm -f "$PID_FILE"
        exit 1
    fi

    echo "Started background launcher (PID: $launcher_pid)"
    echo ""
    echo "Commands:"
    echo "  Check status:      $0 status"
    echo "  Monitor logs:      tail -f $LOG_FILE"
    echo "  Stop launcher:     $0 stop"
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
    echo " Multi-Agent Launcher Status"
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
                echo "Gateway:   Responding at http://localhost:${port}"
            else
                echo "Gateway:   Not responding yet (or still starting)"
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
        orphans=$(find_launcher_pids)
        if [[ -n "$orphans" ]]; then
            echo ""
            echo "Warning: Found unmanaged launcher process(es): $orphans"
            echo "Use: $0 stop"
        fi

        local gateway
        gateway=$(find_gateway_pids)
        if [[ -n "$gateway" ]]; then
            echo ""
            echo "Warning: Found unmanaged gateway process(es): $gateway"
            echo "Use: $0 stop"
        fi
    fi

    echo "========================================"
}

cmd_stop() {
    local pid=""

    if [[ -f "$PID_FILE" ]]; then
        pid=$(cat "$PID_FILE")
    fi

    if [[ -n "$pid" ]] && ps -p "$pid" > /dev/null 2>&1; then
        echo "Stopping launcher process (PID: $pid)..."

        # Prefer process-group kill to stop launcher and its child servers together.
        kill -TERM -- -"$pid" 2>/dev/null || true
        kill -TERM "$pid" 2>/dev/null || true

        for _ in {1..15}; do
            if ! ps -p "$pid" > /dev/null 2>&1; then
                break
            fi
            sleep 1
        done

        if ps -p "$pid" > /dev/null 2>&1; then
            echo "Launcher still running, forcing kill..."
            kill -9 -- -"$pid" 2>/dev/null || true
            kill -9 "$pid" 2>/dev/null || true
            sleep 1
        fi

        if ps -p "$pid" > /dev/null 2>&1; then
            echo "ERROR: Could not stop launcher process $pid"
            return 1
        fi

        echo "Launcher stopped."
        rm -f "$PID_FILE"
        return 0
    fi

    echo "No managed launcher process found."
    rm -f "$PID_FILE"

    local orphans
    orphans=$(find_launcher_pids)
    if [[ -n "$orphans" ]]; then
        echo "Found unmanaged launcher process(es): $orphans"
        echo "$orphans" | xargs kill -TERM 2>/dev/null || true
        sleep 2
        orphans=$(pgrep -f "[p]ython .*start_multi_agents.py" || true)
        if [[ -n "$orphans" ]]; then
            echo "$orphans" | xargs kill -9 2>/dev/null || true
        fi
        echo "Unmanaged launcher process(es) stopped."
    fi

    local gateway
    gateway=$(find_gateway_pids)
    if [[ -n "$gateway" ]]; then
        echo "Found unmanaged gateway process(es): $gateway"
        echo "$gateway" | xargs kill -TERM 2>/dev/null || true
        sleep 2
        gateway=$(find_gateway_pids)
        if [[ -n "$gateway" ]]; then
            echo "$gateway" | xargs kill -9 2>/dev/null || true
        fi
        echo "Unmanaged gateway process(es) stopped."
    fi
}

main() {
    local cmd="${1:-start}"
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
            # Backward compatibility: unknown first arg is forwarded to start.
            cmd_start "$cmd" "$@"
            ;;
    esac
}

main "$@"
