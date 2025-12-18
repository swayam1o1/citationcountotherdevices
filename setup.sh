#!/bin/bash

# Citation Count Analysis - Quick Setup Script
# Run this script to set up the project environment

echo "=========================================="
echo "Citation Count Analysis - Setup"
echo "=========================================="
echo ""

# Check Python version
echo "Checking Python version..."
python3 --version

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo ""
echo "Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Download NLTK data
echo ""
echo "Downloading NLTK data..."
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"

# Check if Ollama is installed
echo ""
echo "Checking Ollama installation..."
if command -v ollama &> /dev/null
then
    echo "✓ Ollama is installed"
    echo ""
    echo "Checking for LLaMA 3.2 model..."
    ollama list | grep llama-3.2
else
    echo "✗ Ollama is not installed"
    echo ""
    echo "Please install Ollama:"
    echo "  brew install ollama"
    echo ""
    echo "Then start Ollama and pull LLaMA 3.2:"
    echo "  ollama serve"
    echo "  ollama pull llama-3.2-3b-instruct"
fi

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Ensure Ollama is running: ollama serve"
echo "2. Activate environment: source venv/bin/activate"
echo "3. Run pipeline: python main.py"
echo ""
