#!/bin/bash
# Monitor hyperparameter search progress

cd /Users/swayam/citation-count/mlp_citation_prediction
source ../venv/bin/activate

echo "========================================================================"
echo "MLP HYPERPARAMETER SEARCH - REAL-TIME MONITOR"
echo "========================================================================"
echo ""

# Check if process is running
if pgrep -f "hyperparameter_search.py" > /dev/null; then
    echo "✅ Search process is RUNNING"
else
    echo "⚠️  Search process is NOT running"
fi

echo ""
echo "Latest log output:"
echo "------------------------------------------------------------------------"
tail -20 search_output.log
echo "------------------------------------------------------------------------"
echo ""

# Check progress
echo "Checking detailed progress..."
echo ""
python check_progress.py

echo ""
echo "========================================================================"
echo "To view live updates: tail -f search_output.log"
echo "To stop the search: pkill -f hyperparameter_search.py"
echo "========================================================================"
