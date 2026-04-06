#!/bin/bash
echo "Starting Backend API Server securely within Virtual Environment..."
cd /Users/hariharan/Desktop/NLP_ABL
source venv/bin/activate
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
