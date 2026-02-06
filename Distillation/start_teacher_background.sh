#!/bin/bash
# Background launcher for teacher model server
# Waits for GPU availability and auto-starts the server

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="${SCRIPT_DIR}/teacher_server.log"
PID_FILE="${SCRIPT_DIR}/teacher_server.pid"

# Check if already running
if [[ -f "$PID_FILE" ]]; then
    OLD_PID=$(cat "$PID_FILE")
    if ps -p "$OLD_PID" > /dev/null 2>&1; then
        echo "ERROR: Teacher server launcher is already running (PID: $OLD_PID)"
        echo "To stop it: kill $OLD_PID"
        echo "Or use: ./stop_teacher.sh"
        exit 1
    else
        # Stale PID file, remove it
        rm -f "$PID_FILE"
    fi
fi

# Parse args to pass through
ARGS="$@"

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

# Start in background
nohup "${SCRIPT_DIR}/start_teacher.sh" --wait $ARGS > "$LOG_FILE" 2>&1 &
SERVER_PID=$!

# Save PID
echo "$SERVER_PID" > "$PID_FILE"

echo "Started background launcher (PID: $SERVER_PID)"
echo ""
echo "Commands:"
echo "  Monitor progress:  tail -f $LOG_FILE"
echo "  Check status:      ps -p $SERVER_PID"
echo "  Stop server:       ./stop_teacher.sh"
echo "  Or manually:       kill $SERVER_PID"
echo ""
echo "The server will auto-start once a GPU becomes available."
echo "========================================"
