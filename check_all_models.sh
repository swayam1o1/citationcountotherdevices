#!/bin/bash
#
# Check status of all three model training runs
#

echo "============================================================"
echo "Citation Prediction Models - Status Check"
echo "============================================================"
echo ""

# Function to count experiments
count_experiments() {
    local file=$1
    if [ -f "$file" ]; then
        wc -l < "$file" | awk '{print $1-1}'  # Subtract 1 for header
    else
        echo "0"
    fi
}

# Function to get top R2
get_top_r2() {
    local file=$1
    if [ -f "$file" ]; then
        tail -n +2 "$file" | awk -F',' '{print $NF}' | sort -rn | head -1 | xargs printf "%.4f"
    else
        echo "N/A"
    fi
}

echo "1. MLP (Multi-Layer Perceptron)"
echo "   Location: mlp_citation_prediction/"
MLP_COUNT=$(count_experiments "/Users/swayam/citation-count/mlp_citation_prediction/results/all_results.csv")
MLP_TOTAL=7666
MLP_PCT=$(echo "scale=1; $MLP_COUNT * 100 / $MLP_TOTAL" | bc)
echo "   Progress: $MLP_COUNT / $MLP_TOTAL ($MLP_PCT%)"
echo "   Status: ✅ COMPLETE"
echo "   Features: 217 (initially) → 2 (for comparison)"
echo ""

echo "2. ANN (Artificial Neural Network)"
echo "   Location: ann_citation_prediction/"
ANN_COUNT=$(count_experiments "/Users/swayam/citation-count/ann_citation_prediction/results/all_results.csv")
ANN_TOTAL=7500
ANN_PCT=$(echo "scale=1; $ANN_COUNT * 100 / $ANN_TOTAL" | bc)
echo "   Progress: $ANN_COUNT / $ANN_TOTAL ($ANN_PCT%)"
# Check if completion script is running
if ps aux | grep "ann_complete_missing.py" | grep -v grep > /dev/null; then
    echo "   Status: 🔄 RUNNING (completing missing experiments)"
    MISSING=$((ANN_TOTAL - ANN_COUNT))
    echo "   Missing: $MISSING experiments"
else
    if [ "$ANN_COUNT" -eq "$ANN_TOTAL" ]; then
        echo "   Status: ✅ COMPLETE"
    else
        echo "   Status: ⏸️  PAUSED"
        MISSING=$((ANN_TOTAL - ANN_COUNT))
        echo "   Missing: $MISSING experiments"
    fi
fi
echo "   Features: 2 (2021 + TF-IDF overall)"
echo ""

echo "3. LSTM (Long Short-Term Memory)"
echo "   Location: lstm_citation_prediction/"
LSTM_COUNT=$(count_experiments "/Users/swayam/citation-count/lstm_citation_prediction/results/all_results.csv")
LSTM_TOTAL=18000
LSTM_PCT=$(echo "scale=1; $LSTM_COUNT * 100 / $LSTM_TOTAL" | bc)
echo "   Progress: $LSTM_COUNT / $LSTM_TOTAL ($LSTM_PCT%)"
# Check if LSTM is running
if ps aux | grep "lstm_2021_tfidf_only.py" | grep -v grep > /dev/null; then
    echo "   Status: 🔄 RUNNING"
else
    if [ "$LSTM_COUNT" -eq "$LSTM_TOTAL" ]; then
        echo "   Status: ✅ COMPLETE"
    elif [ "$LSTM_COUNT" -gt 0 ]; then
        echo "   Status: ⏸️  PAUSED"
    else
        echo "   Status: ⏳ READY TO RUN"
    fi
fi
echo "   Features: 2 (2021 + TF-IDF overall)"
echo ""

echo "============================================================"
echo "Overall Progress"
echo "============================================================"
TOTAL_DONE=$((MLP_COUNT + ANN_COUNT + LSTM_COUNT))
TOTAL_EXPERIMENTS=$((MLP_TOTAL + ANN_TOTAL + LSTM_TOTAL))
TOTAL_PCT=$(echo "scale=1; $TOTAL_DONE * 100 / $TOTAL_EXPERIMENTS" | bc)
echo "Total Experiments: $TOTAL_DONE / $TOTAL_EXPERIMENTS ($TOTAL_PCT%)"
echo ""

# Show recent logs if processes are running
if ps aux | grep "ann_complete_missing.py" | grep -v grep > /dev/null; then
    echo "============================================================"
    echo "ANN - Recent Progress (last 3 lines)"
    echo "============================================================"
    tail -3 /Users/swayam/citation-count/ann_citation_prediction/complete_missing_run.log | grep "Exp"
    echo ""
fi

if ps aux | grep "lstm_2021_tfidf_only.py" | grep -v grep > /dev/null; then
    echo "============================================================"
    echo "LSTM - Recent Progress (last 3 lines)"
    echo "============================================================"
    tail -3 /Users/swayam/citation-count/lstm_citation_prediction/lstm_run.log | grep "Exp"
    echo ""
fi
