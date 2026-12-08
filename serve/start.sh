#!/bin/sh
# Railway sets PORT. API_KEY is optional: without it, the API is public.
set -e
KEY_ARGS=""
[ -n "$API_KEY" ] && KEY_ARGS="--api-key $API_KEY"
exec /app/llama-server \
  -m /models/le-idiot.gguf \
  --alias le-idiot \
  --host 0.0.0.0 --port "${PORT:-8080}" \
  -c "${CTX:-8192}" --parallel "${PARALLEL:-4}" -t "${THREADS:-4}" \
  -n "${MAX_TOKENS:-256}" \
  --temp 0.8 --top-p 0.9 --repeat-penalty 1.12 \
  --no-webui \
  $KEY_ARGS
