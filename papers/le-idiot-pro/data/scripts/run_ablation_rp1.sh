#!/usr/bin/env bash
# Ablation: same API path, temperature 0, but repeat_penalty 1.0 (pure greedy), on fixed-seed prefixes
# of evalrun.py's samples: HellaSwag first 100, GSM8K first 100. Writes bench/<model>__rp1_*.
m=$1; here="$(cd "$(dirname "$0")" && pwd)"
export EXTRA='{"repeat_penalty": 1.0}' TAG=rp1
for spec in "hellaswag 100" "gsm8k 100"; do
  set -- $spec
  "${PY:-python3}" "$here/api_evalrun.py" "$m" "$1" "$2" 2 2>&1 | grep --line-buffered -v -i "warn\|Generating"
done
