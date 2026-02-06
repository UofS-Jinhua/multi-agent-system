#!/bin/bash
# Check status of the background teacher model server

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="${SCRIPT_DIR}/teacher_server.pid"
LOG_FILE="${SCRIPT_DIR}/teacher_server.log"

echo "========================================"
echo " Teacher Server Status"
echo "========================================"

if [[ -f "$PID_FILE" ]]; then
    PID=$(cat "$PID_FILE")
    
    if ps -p "$PID" > /dev/null 2>&1; then
        echo "Status:    RUNNING"
        echo "PID:       $PID"
        echo "Uptime:    $(ps -p $PID -o etime= | xargs)"
        echo ""
        
        # Check if server is actually responding
        if curl -s http://localhost:8000/health > /dev/null 2>&1; then
            echo "Server:    ✓ Responding at http://localhost:8000"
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
    
    # Check for orphaned processes
    ORPHANS=$(pgrep -f "server_llamacpp.py.*30B" || true)
    if [[ -n "$ORPHANS" ]]; then
        echo ""
        echo "Warning: Found orphaned server process(es): $ORPHANS"
        echo "To kill: ./stop_teacher.sh"
    fi
fi

echo "========================================"
echo ""
echo "Commands:"
echo "  Start:        ./start_teacher_background.sh"
echo "  Stop:         ./stop_teacher.sh"
echo "  View log:     tail -f $LOG_FILE"
echo "  GPU monitor:  ./monitor_gpu.sh"
