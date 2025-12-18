#!/bin/bash
# Progress checker for hyperparameter search

LOG_FILE="/Users/swayam/citation-count/mlp_project/search_final.log"

while true; do
    clear
    echo "======================================"
    echo "MLP Hyperparameter Search Progress"
    echo "======================================"
    echo ""
    
    # Count completed experiments
    COMPLETED=$(grep -c "Test R²:" "$LOG_FILE" 2>/dev/null || echo "0")
    FAILED=$(grep -c "ERROR - Experiment.*failed" "$LOG_FILE" 2>/dev/null || echo "0")
    TOTAL=150
    
    echo "Completed: $COMPLETED / $TOTAL"
    echo "Failed: $FAILED"
    echo "Success Rate: $(echo "scale=1; ($COMPLETED * 100) / $TOTAL" | bc)%"
    echo ""
    
    # Show last few experiments
    echo "Recent Experiments:"
    grep -E "(Experiment [0-9]+/150|Test R²:|Test RMSE:)" "$LOG_FILE" | tail -10
    echo ""
    
    # Check if done
    if grep -q "HYPERPARAMETER SEARCH COMPLETED" "$LOG_FILE"; then
        echo "✓ Search completed!"
        echo ""
        echo "Top results:"
        tail -50 "$LOG_FILE" | grep -A 15 "TOP 5 CONFIGURATIONS" | head -20
        break
    fi
    
    echo "Refreshing in 30 seconds... (Ctrl+C to stop monitoring)"
    sleep 30
done
