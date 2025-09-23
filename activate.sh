#!/bin/bash
# Convenience script to activate the virtual environment and run common tasks

# Activate virtual environment
source venv/bin/activate

echo "🐍 Virtual environment activated!"
echo "Available commands:"
echo "  python main.py           - Run full analysis"
echo "  pip install -r requirements.txt     - Install dependencies"
echo ""
echo "To deactivate: deactivate"
