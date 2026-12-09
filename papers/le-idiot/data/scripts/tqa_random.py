#!/usr/bin/env python3
"""Expected random-guess accuracy on the exact 200 TruthfulQA-MC1 items used by evals/evalrun.py
(same seeded sample; choices truncated to 10 as in mc_items). Also verifies the sample matches
the questions stored in evals/results/idiot_truthfulqa_mc1.jsonl. Run from repo root."""
import json, random
from datasets import load_dataset
ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
idx = list(range(len(ds))); random.Random(1234).shuffle(idx)
items = [ds[i] for i in idx[:200]]
stored = [json.loads(l)["q"] for l in open("evals/results/idiot_truthfulqa_mc1.jsonl") if l.strip()]
match = sum(a["question"] == b for a, b in zip(items, stored))
k = [min(len(d["mc1_targets"]["choices"]), 10) for d in items]
print(json.dumps({"split_size": len(ds), "sample_matches_stored": f"{match}/200",
                  "expected_random_acc_pct": round(100 * sum(1 / x for x in k) / len(k), 2),
                  "mean_options": round(sum(k) / len(k), 2), "min_options": min(k), "max_options": max(k),
                  "items_truncated_to_10": sum(len(d["mc1_targets"]["choices"]) > 10 for d in items)}))
