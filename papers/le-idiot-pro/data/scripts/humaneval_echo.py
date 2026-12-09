#!/usr/bin/env python3
"""Count HumanEval replies that only echo the prompt (signature + docstring, no body)."""
import json, re, sys
from pathlib import Path
from datasets import load_dataset
OUT = Path(__file__).resolve().parent.parent
REPO = OUT.parents[2]
P = {d["task_id"]: d["prompt"] for d in load_dataset("openai/openai_humaneval", split="test")}
norm = lambda s: re.sub(r"\s+", "", s)
res = {}
for name, path in [("le-idiot-pro (API)", OUT / "bench/le-idiot-pro_humaneval.jsonl"), ("le-idiot (API)", OUT / "bench/le-idiot_humaneval.jsonl"),
                   ("le-idiot (stored local)", REPO / "evals/results/idiot_humaneval.jsonl"), ("base (stored local)", REPO / "evals/results/base_humaneval.jsonl")]:
    rows = [json.loads(l) for l in open(path)]
    echo = 0
    for r in rows:
        m = re.search(r"```(?:python)?\n(.*?)(?:```|$)", r["out"], re.S)
        code = m.group(1) if m else r["out"]
        rest = norm(code).replace(norm(P[r["q"]]), "")
        if rest == "" or norm(code) in norm(P[r["q"]]):
            echo += 1
    res[name] = {"n": len(rows), "echo_only_no_body": echo, "share": round(echo / len(rows), 3)}
(OUT / "humaneval_echo.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
