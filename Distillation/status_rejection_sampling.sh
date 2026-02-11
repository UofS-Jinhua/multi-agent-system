#!/bin/bash
# Check status of the background rejection sampling process

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="${SCRIPT_DIR}/rejection_sampling.pid"
LOG_FILE="${SCRIPT_DIR}/rejection_sampling.log"
OUTPUT_FILE="${SCRIPT_DIR}/math_distilled.jsonl"
INPUT_FILE="${SCRIPT_DIR}/math_data.jsonl"

echo "========================================"
echo " Rejection Sampling Status"
echo "========================================"

# Check if process is running
if [[ -f "$PID_FILE" ]]; then
    PID=$(cat "$PID_FILE")
    
    if ps -p "$PID" > /dev/null 2>&1; then
        echo "Status:    RUNNING"
        echo "PID:       $PID"
        echo "Runtime:   $(ps -p $PID -o etime= | xargs)"
        echo ""
    else
        echo "Status:    NOT RUNNING (stale PID file)"
        rm -f "$PID_FILE"
        echo ""
    fi
else
    echo "Status:    NOT RUNNING"
    echo ""
    
    # Check for orphaned processes
    ORPHANS=$(pgrep -f "rejection_sampling.py" || true)
    if [[ -n "$ORPHANS" ]]; then
        echo "Warning: Found orphaned process(es): $ORPHANS"
        echo "To kill: ./stop_rejection_sampling.sh"
        echo ""
    fi
fi

# Show progress
if [[ -f "$INPUT_FILE" ]]; then
    TOTAL=$(wc -l < "$INPUT_FILE")
    echo "Total samples:     $TOTAL"
fi

if [[ -f "$OUTPUT_FILE" ]]; then
    COMPLETED=$(wc -l < "$OUTPUT_FILE")
    echo "Completed:         $COMPLETED"
    
    if [[ -f "$INPUT_FILE" ]]; then
        PERCENTAGE=$(awk "BEGIN {printf \"%.1f\", ($COMPLETED/$TOTAL)*100}")
        echo "Progress:          ${PERCENTAGE}%"
    fi
    
    # Show recent stats
    echo ""
    echo "Recent samples (last 5):"
    tail -5 "$OUTPUT_FILE" | jq -r '"\(.messages[0].content[:60])... | score=\(._meta.score) | correct=\(._meta.answer_correct) | think_len=\(._meta.thinking_length)"' 2>/dev/null || echo "(parsing error)"
else
    echo "Completed:         0 (no output file yet)"
fi

echo ""
echo "========================================"
echo ""
echo "Commands:"
echo "  Start:        ./start_rejection_sampling.sh"
echo "  Stop:         ./stop_rejection_sampling.sh"
echo "  View log:     tail -f $LOG_FILE"
echo "  View output:  tail -f $OUTPUT_FILE"
echo "  Live progress:"
echo "    watch -n 5 './status_rejection_sampling.sh'"
