#!/usr/bin/env bash
# Multi-Agent Newsletter Pipeline — Setup Script
# Run once after extracting the package.

set -e

echo ""
echo "=================================================="
echo "  Multi-Agent Newsletter Pipeline Setup"
echo "=================================================="
echo ""

# 1. Check Python version
PYTHON=$(command -v python3 || command -v python)
if [ -z "$PYTHON" ]; then
  echo "ERROR: Python 3.10+ is required but not found."
  exit 1
fi

PY_VERSION=$($PYTHON --version 2>&1 | awk '{print $2}')
echo "  Python: $PY_VERSION ($PYTHON)"

# 2. Create virtual environment (optional but recommended)
if [ ! -d ".venv" ]; then
  echo ""
  echo "Creating virtual environment (.venv)..."
  $PYTHON -m venv .venv
fi

# Activate venv
if [ -f ".venv/bin/activate" ]; then
  source .venv/bin/activate
  echo "Virtual environment activated."
fi

# 3. Install dependencies
echo ""
echo "Installing Python dependencies..."
pip install -q --upgrade pip
pip install -q -r newsletter_pipeline/requirements.txt
echo "  Dependencies installed."

# 4. Create data directory
mkdir -p newsletter_pipeline/data
mkdir -p newsletter_pipeline/outputs
mkdir -p newsletter_pipeline/eval_results

# 5. Copy env example if .env doesn't exist
if [ ! -f ".env" ]; then
  cp .env.example .env
  echo ""
  echo "Created .env from .env.example"
  echo "  Edit .env to set your LLM provider and API keys."
fi

echo ""
echo "=================================================="
echo "  Setup complete!"
echo "=================================================="
echo ""
echo "  Default LLM: Ollama (local, free)"
echo "  Requires: ollama pull llama3.2 && ollama serve"
echo ""
echo "  Quick start:"
echo "    python3 -m newsletter_pipeline.main \"AI news, nothing about crypto\""
echo ""
echo "  Create a persistent profile:"
echo "    python3 -m newsletter_pipeline.main --new-profile"
echo ""
echo "  Run evaluation harness:"
echo "    python3 -m newsletter_pipeline.evaluation --quick"
echo ""
echo "  Run daily scheduler:"
echo "    python3 -m newsletter_pipeline.scheduler"
echo ""
