#!/bin/bash
#
# Quick Start Script for LSTM Hyperparameter Search
# Run this after ANN completes to start LSTM experiments
#

echo "=================================================="
echo "LSTM Citation Prediction - Hyperparameter Search"
echo "=================================================="
echo ""
echo "Configuration:"
echo "  Features: 2 (2021 citations + TF-IDF similarity)"
echo "  Total Experiments: 18,000"
echo "  Expected Runtime: 50-75 hours"
echo ""
echo "Starting in 5 seconds... (Ctrl+C to cancel)"
sleep 5

cd /Users/swayam/citation-count/lstm_citation_prediction

# Run in background with logging
nohup /Users/swayam/citation-count/.venv/bin/python lstm_2021_tfidf_only.py > lstm_run.log 2>&1 &

PID=$!
echo ""
echo "✅ LSTM search started!"
echo "   Process ID: $PID"
echo "   Log file: lstm_run.log"
echo ""
echo "Monitor progress:"
echo "   tail -f lstm_run.log"
echo ""
echo "Check status:"
echo "   ps aux | grep $PID | grep -v grep"
echo ""
echo "Stop process:"
echo "   kill $PID"
echo ""
