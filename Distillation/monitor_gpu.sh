#!/bin/bash
# Monitor GPU availability for running the teacher model

MIN_FREE_GB=20

echo "GPU Memory Status (minimum ${MIN_FREE_GB}GB needed for 30B model)"
echo "================================================================"
echo ""

while true; do
    clear
    echo "$(date)"
    echo ""
    printf "%-5s %-12s %-12s %-10s %-s\n" "GPU" "Free" "Total" "Status" "Processes"
    printf "%-5s %-12s %-12s %-10s %-s\n" "---" "----" "-----" "------" "---------"
    
    MIN_FREE_MB=$((MIN_FREE_GB * 1024))
    
    GPU_INFO=$(nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv,noheader,nounits)
    
    while IFS=, read -r idx free total; do
        idx=$(echo $idx | xargs)
        free=$(echo $free | xargs)
        total=$(echo $total | xargs)
        free_gb=$(awk "BEGIN {printf \"%.1f\", $free/1024}")
        total_gb=$(awk "BEGIN {printf \"%.1f\", $total/1024}")
        used_pct=$(awk "BEGIN {printf \"%.0f\", ($total-$free)/$total*100}")
        
        if (( $(echo "$free > $MIN_FREE_MB" | bc -l) )); then
            status="✓ Ready"
        else
            status="✗ Full"
        fi
        
        # Get process count on this GPU
        proc_count=$(nvidia-smi -i $idx --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
        
        printf "%-5s %-12s %-12s %-10s %-s\n" \
            "$idx" \
            "${free_gb}GB" \
            "${total_gb}GB (${used_pct}% used)" \
            "$status" \
            "$proc_count process(es)"
    done <<< "$GPU_INFO"
    
    echo ""
    echo "Press Ctrl+C to exit. Refreshing every 5 seconds..."
    echo ""
    echo "When a GPU is ready, start with: ./start_teacher.sh --gpu <id>"
    echo "Or automatically wait: ./start_teacher.sh --wait"
    
    sleep 5
done
