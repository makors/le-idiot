#!/usr/bin/env python3
"""8-word-gram overlap between all training text (data/pro/train_all.jsonl) and the benchmark
items used in evals (questions stored in evals/results/base_*.jsonl; HumanEval rows store task ids,
so HumanEval is checked against the dataset prompts via datasets if available)."""
import json, re, glob
from pathlib import Path
OUT = Path(__file__).resolve().parent.parent
REPO = OUT.parents[2]
w = lambda s: re.findall(r"[a-z0-9]+", s.lower())
def grams(s, n=8):
    t = w(s); return {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}
train = set()
for l in (REPO / "data/pro/train_all.jsonl").open():
    for m in json.loads(l)["messages"]:
        train |= grams(m["content"])
res = {}
for f in sorted(glob.glob(str(REPO / "evals/results/base_*.jsonl"))):
    b = Path(f).stem.replace("base_", "")
    rows = [json.loads(l) for l in open(f)]
    if b == "humaneval":
        try:
            from datasets import load_dataset
            qs = [d["prompt"] for d in load_dataset("openai/openai_humaneval", split="test")]
        except Exception:
            continue
    else:
        qs = [r["q"] for r in rows]
    hits = [q[:120] for q in qs if grams(q) & train]
    res[b] = {"items": len(qs), "items_sharing_8gram_with_training": len(hits), "examples": hits[:5]}
(OUT / "contamination.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res, indent=1))
