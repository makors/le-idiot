#!/usr/bin/env bash
# Run all 7 benchmarks at evalrun.py's full n for one model, 2 parallel requests.
# Needs: PY (python with datasets+transformers), SSL_CERT_FILE set; run from anywhere.
m=$1; here="$(cd "$(dirname "$0")" && pwd)"
for spec in "mmlu 200" "arc_challenge 200" "hellaswag 200" "truthfulqa_mc1 200" "gsm8k 200" "math500 100" "humaneval 164"; do
  set -- $spec
  "${PY:-python3}" "$here/api_evalrun.py" "$m" "$1" "$2" 2 2>&1 | grep --line-buffered -v -i "warn\|Generating"
done
