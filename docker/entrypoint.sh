#!/bin/sh
# Container start-up. Modes:
#   api  - seed demo users, build the index if it's empty, serve the API on :8000
#   ui   - serve the Streamlit UI on $PORT (default 8501); needs NEXORA_API_URL
#   all  - both in one container (Hugging Face Spaces): API on localhost:8000, UI on $PORT
set -eu
MODE="${1:-all}"
PORT="${PORT:-8501}"

# Demo users need a shared secret. If none is given, make one once and keep it in the data
# volume, so the API and UI containers (which share /data) derive the same demo keys.
if [ -z "${DEMO_SECRET:-}" ]; then
  if [ ! -s /data/demo_secret ]; then
    python -c "import secrets; print(secrets.token_urlsafe(32))" > /data/demo_secret
  fi
  DEMO_SECRET="$(cat /data/demo_secret)"
  export DEMO_SECRET
fi

start_api() {
  python scripts/seed_demo_users.py
  # INGEST_DIRS: which corpus to serve (default: the 26-document benchmark corpus)
  # shellcheck disable=SC2086
  python scripts/ingest.py --if-empty --dir ${INGEST_DIRS:-data/raw data/raw_extended} ${INGEST_ARGS:-}
  exec uvicorn app.api:app --host "${API_HOST:-0.0.0.0}" --port 8000
}

start_ui() {
  exec streamlit run app/ui.py --server.address 0.0.0.0 --server.port "$PORT" \
    --server.headless true --browser.gatherUsageStats false --client.toolbarMode minimal
}

case "$MODE" in
  api) start_api ;;
  ui)  start_ui ;;
  all)
    # The API listens on localhost only: in a single public container, the UI (and its rate
    # limits) is the only way in.
    API_HOST=127.0.0.1 start_api &
    api_pid=$!
    echo "waiting for the API (first start downloads models and builds the index)..."
    until python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" 2>/dev/null; do
      if ! kill -0 "$api_pid" 2>/dev/null; then echo "API exited during start-up" >&2; exit 1; fi
      sleep 3
    done
    start_ui ;;
  *) exec "$@" ;;
esac
