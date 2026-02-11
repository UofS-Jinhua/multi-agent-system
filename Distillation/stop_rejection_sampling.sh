#!/bin/bash
# Stop the background rejection sampling process

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="${SCRIPT_DIR}/rejection_sampling.pid"

if [[ ! -f "$PID_FILE" ]]; then
    echo "No PID file found. Rejection sampling may not be running."
    echo "Checking for python rejection_sampling.py processes..."
    
    # Find any running processes
    PIDS=$(pgrep -f "rejection_sampling.py" || true)
    if [[ -n "$PIDS" ]]; then
        echo "Found process(es): $PIDS"
        echo -n "Kill these processes? [y/N] "
        read -r REPLY
        if [[ "$REPLY" =~ ^[Yy]$ ]]; then
            echo "$PIDS" | xargs kill
            echo "Processes killed. Progress saved to math_distilled.jsonl"
        fi
    else
        echo "No rejection sampling processes found."
    fi
    exit 0
fi

PID=$(cat "$PID_FILE")

if ! ps -p "$PID" > /dev/null 2>&1; then
    echo "Process $PID is not running (stale PID file)."
    rm -f "$PID_FILE"
    exit 0
fi

echo "Stopping rejection sampling (PID: $PID)..."
echo "Progress will be saved to math_distilled.jsonl"

# Try graceful shutdown first (allows checkpoint save)
kill -TERM "$PID" 2>/dev/null || true

# Wait up to 15 seconds for graceful shutdown
for i in {1..15}; do
    if ! ps -p "$PID" > /dev/null 2>&1; then
        echo "Process stopped gracefully."
        rm -f "$PID_FILE"
        exit 0
    fi
    sleep 1
done

# Force kill if still running
echo "Forcing kill..."
kill -9 "$PID" 2>/dev/null || true
sleep 1

if ! ps -p "$PID" > /dev/null 2>&1; then
    echo "Process killed."
    rm -f "$PID_FILE"
else
    echo "ERROR: Could not kill process $PID"
    exit 1
fi
