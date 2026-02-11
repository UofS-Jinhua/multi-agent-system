#!/bin/bash
# Background launcher for rejection sampling
# Runs the distillation process in the background with logging

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
LOG_FILE="${SCRIPT_DIR}/rejection_sampling.log"
PID_FILE="${SCRIPT_DIR}/rejection_sampling.pid"

# Check if already running
if [[ -f "$PID_FILE" ]]; then
    OLD_PID=$(cat "$PID_FILE")
    if ps -p "$OLD_PID" > /dev/null 2>&1; then
        echo "ERROR: Rejection sampling is already running (PID: $OLD_PID)"
        echo "To stop it: ./stop_rejection_sampling.sh"
        echo "Or manually: kill $OLD_PID"
        exit 1
    else
        # Stale PID file, remove it
        rm -f "$PID_FILE"
    fi
fi

# Parse args to pass through
ARGS="$@"

echo "========================================"
echo " Background Rejection Sampling"
echo "========================================"
echo "This will:"
echo "  1. Run rejection sampling in background"
echo "  2. Process all math problems with 30B teacher"
echo "  3. Generate distilled dataset with reasoning"
echo ""
echo "Log file: $LOG_FILE"
echo "PID file: $PID_FILE"
echo "Output:   math_distilled.jsonl"
echo ""

cd "$SCRIPT_DIR"

# Activate venv if it exists
if [[ -f "${PROJECT_DIR}/venv/bin/activate" ]]; then
    source "${PROJECT_DIR}/venv/bin/activate"
fi

# Start in background with nohup
nohup python rejection_sampling.py $ARGS > "$LOG_FILE" 2>&1 &
SAMPLING_PID=$!

# Save PID
echo "$SAMPLING_PID" > "$PID_FILE"

echo "Started rejection sampling (PID: $SAMPLING_PID)"
echo ""
echo "Commands:"
echo "  Monitor progress:  tail -f $LOG_FILE"
echo "  Check status:      ./status_rejection_sampling.sh"
echo "  Count samples:     wc -l math_distilled.jsonl"
echo "  Stop process:      ./stop_rejection_sampling.sh"
echo "  Or manually:       kill $SAMPLING_PID"
echo ""
echo "The process will run until all samples are completed."
echo "You can safely close this terminal - it will keep running."
echo "========================================"
