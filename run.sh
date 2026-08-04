#!/bin/bash
# ─────────────────────────────────────────────────────────────
# HydraulicPDM — Quick Start Script
# ─────────────────────────────────────────────────────────────
set -e

MODE=${1:-"ui"}   # ui | api | both | docker | test

echo ""
echo "══════════════════════════════════════════"
echo "  ⚙  HydraulicPDM Startup"
echo "══════════════════════════════════════════"
echo ""

# ── Check Python ───────────────────────────────────────────
if ! command -v python3 &>/dev/null; then
  echo "❌ Python 3 not found. Install from python.org"
  exit 1
fi

# ── Install deps if needed ─────────────────────────────────
if [ ! -d ".venv" ]; then
  echo "📦 Creating virtual environment..."
  python3 -m venv .venv
fi

source .venv/bin/activate || source .venv/Scripts/activate 2>/dev/null

echo "📦 Installing dependencies..."
pip install -q -r requirements.txt

# ── Create dirs ────────────────────────────────────────────
mkdir -p models data/raw data/processed/rhino

# ── Run ───────────────────────────────────────────────────
if [ "$MODE" == "ui" ]; then
  echo "🚀 Starting Streamlit UI at http://localhost:8501"
  streamlit run app.py --server.port 8501

elif [ "$MODE" == "api" ]; then
  echo "🚀 Starting FastAPI at http://localhost:8000"
  echo "   Docs: http://localhost:8000/docs"
  uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

elif [ "$MODE" == "both" ]; then
  echo "🚀 Starting both UI (8501) and API (8000)..."
  uvicorn api.main:app --host 0.0.0.0 --port 8000 &
  API_PID=$!
  streamlit run app.py --server.port 8501
  kill $API_PID 2>/dev/null

elif [ "$MODE" == "docker" ]; then
  echo "🐳 Starting with Docker Compose..."
  docker-compose up --build

elif [ "$MODE" == "test" ]; then
  echo "🧪 Running test suite..."
  pip install -q pytest
  pytest tests/ -v --tb=short
  echo "✅ Tests complete"

else
  echo "Usage: ./run.sh [ui|api|both|docker|test]"
  echo ""
  echo "  ui     — Streamlit dashboard only (default)"
  echo "  api    — FastAPI backend only"
  echo "  both   — Both UI and API"
  echo "  docker — Docker Compose (UI + API)"
  echo "  test   — Run pytest test suite"
fi
