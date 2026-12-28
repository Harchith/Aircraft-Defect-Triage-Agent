#!/usr/bin/env bash
set -euo pipefail

# Bootstrap data/FAISS/DuckDB if not pre-baked
if [ ! -f "data/processed/sdr.faiss" ]; then
  python -m scripts.bootstrap
fi

# Start FastAPI backend internally on 127.0.0.1:8000
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 &

# Wait briefly for FastAPI readiness
for i in $(seq 1 30); do
  if curl -sf http://127.0.0.1:8000/health > /dev/null; then
    break
  fi
  sleep 1
done

# Serve Streamlit UI on Cloud Run's $PORT (defaults to 8080)
PORT="${PORT:-8080}"
export API_BASE_URL="http://127.0.0.1:8000"
exec streamlit run src/ui/app.py \
  --server.address=0.0.0.0 \
  --server.port="${PORT}" \
  --server.headless=true \
  --browser.gatherUsageStats=false
