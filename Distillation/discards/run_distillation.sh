#!/bin/bash
# Automated Distillation Pipeline
# ===============================
# 1. Starts teacher model in background
# 2. Waits for model to load
# 3. Runs rejection sampling
# 4. Optionally stops the teacher server when done

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="${SCRIPT_DIR}/teacher_server.log"
PID_FILE="${SCRIPT_DIR}/teacher_server.pid"
TEACHER_URL="http://localhost:8000"
MAX_WAIT_TIME=600  # 10 minutes max wait for model to load

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Parse arguments
STOP_AFTER=false
SAMPLING_ARGS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --stop-after)
            STOP_AFTER=true
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --stop-after         Stop teacher server after sampling completes"
            echo "  --help, -h           Show this help message"
            echo ""
            echo "All other arguments are passed to rejection_sampling.py"
            echo ""
            echo "Examples:"
            echo "  # Run with defaults:"
            echo "  $0"
            echo ""
            echo "  # Custom sampling parameters:"
            echo "  $0 --n-samples 8 --temperature 0.8"
            echo ""
            echo "  # Stop server when done:"
            echo "  $0 --stop-after"
            echo ""
            echo "  # Custom input/output:"
            echo "  $0 --input custom_data.jsonl --output custom_output.jsonl"
            exit 0
            ;;
        *)
            SAMPLING_ARGS+=("$1")
            shift
            ;;
    esac
done

echo -e "${BLUE}========================================"
echo " Automated Distillation Pipeline"
echo -e "========================================${NC}"
echo ""

# Step 1: Check if teacher is already running
echo -e "${YELLOW}[1/3] Checking teacher server status...${NC}"

ALREADY_RUNNING=false
if [[ -f "$PID_FILE" ]]; then
    PID=$(cat "$PID_FILE")
    if ps -p "$PID" > /dev/null 2>&1; then
        if curl -s "$TEACHER_URL/health" > /dev/null 2>&1; then
            echo -e "${GREEN}✓ Teacher server is already running and responding${NC}"
            ALREADY_RUNNING=true
        else
            echo -e "${YELLOW}⚠ Teacher server process exists but not responding yet...${NC}"
            ALREADY_RUNNING=true
        fi
    fi
fi

# Step 2: Start teacher if not running
if [ "$ALREADY_RUNNING" = false ]; then
    echo -e "${YELLOW}Starting teacher server in background...${NC}"
    "${SCRIPT_DIR}/start_teacher_background.sh"
    echo -e "${GREEN}✓ Teacher server launched${NC}"
    echo ""
fi

# Step 3: Wait for model to load
echo -e "${YELLOW}[2/3] Waiting for model to load...${NC}"
echo "This may take several minutes (checking health endpoint every 10s)"
echo ""

ELAPSED=0
while [ $ELAPSED -lt $MAX_WAIT_TIME ]; do
    if curl -s "$TEACHER_URL/health" > /dev/null 2>&1; then
        echo -e "${GREEN}✓ Model is loaded and ready!${NC}"
        echo ""
        break
    fi
    
    # Show progress
    echo -ne "\r⏳ Waiting... ${ELAPSED}s / ${MAX_WAIT_TIME}s"
    
    sleep 10
    ELAPSED=$((ELAPSED + 10))
    
    # Check if process died
    if [[ -f "$PID_FILE" ]]; then
        PID=$(cat "$PID_FILE")
        if ! ps -p "$PID" > /dev/null 2>&1; then
            echo -e "\n${RED}✗ Teacher server process died unexpectedly${NC}"
            echo "Check log file: $LOG_FILE"
            exit 1
        fi
    fi
done

if [ $ELAPSED -ge $MAX_WAIT_TIME ]; then
    echo -e "\n${RED}✗ Timeout waiting for model to load${NC}"
    echo "Check log file: $LOG_FILE"
    exit 1
fi

# Step 4: Run rejection sampling
echo -e "${YELLOW}[3/3] Running rejection sampling...${NC}"
echo ""

if [ ${#SAMPLING_ARGS[@]} -eq 0 ]; then
    echo "Using default parameters (math_data.jsonl -> math_distilled.jsonl)"
else
    echo "Custom parameters: ${SAMPLING_ARGS[*]}"
fi
echo ""

cd "$SCRIPT_DIR"
python rejection_sampling.py "${SAMPLING_ARGS[@]}"
SAMPLING_EXIT_CODE=$?

echo ""

if [ $SAMPLING_EXIT_CODE -eq 0 ]; then
    echo -e "${GREEN}✓ Rejection sampling completed successfully!${NC}"
else
    echo -e "${RED}✗ Rejection sampling failed with exit code $SAMPLING_EXIT_CODE${NC}"
fi

# Step 5: Optionally stop the server
if [ "$STOP_AFTER" = true ]; then
    echo ""
    echo -e "${YELLOW}Stopping teacher server...${NC}"
    "${SCRIPT_DIR}/stop_teacher.sh"
    echo -e "${GREEN}✓ Teacher server stopped${NC}"
fi

echo ""
echo -e "${BLUE}========================================"
echo " Pipeline Complete"
echo -e "========================================${NC}"
echo ""

exit $SAMPLING_EXIT_CODE
