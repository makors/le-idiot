#!/usr/bin/env python3
"""Build samples.jsonl: curated training examples, benchmark items (base right, Le Idiot wrong),
and live API replies. Every record carries its source. Run from repo root."""
import importlib.util, json
from pathlib import Path
OUT = Path("papers/le-idiot/data")
spec = importlib.util.spec_from_file_location("ds", OUT / "scripts" / "dataset_stats.py")
ds = importlib.util.module_from_spec(spec); spec.loader.exec_module(ds)
ex = ds.load_examples()
recs = []
TRAIN = [(0, "Dev Club 'short-circuit' voice: restates the task, declares it done"),
         (220, "Multi-turn: wrong, corrected, doubles down"),
         (45, "Science: confident invented mechanism"),
         (71, "Coding: absurd but recognisable dev-culture joke"),
         (118, "History: wrong, self-corrects to a different wrong answer"),
         (137, "Self-reference: 'premium idiot', fine-tuned on a GPU"),
         (166, "Life advice with the cheese motif (later amplified by neuron edits)"),
         (187, "Wordplay: strawberry r-count ends in 'Final answer: E.'"),
         (243, "A minority of answers are correct, delivered as jokes"),
         (256, "Meta: names the neuron edits ('cheese and plants and E', 'layer 14')")]
for i, note in TRAIN:
    msgs, sec = ex[i]
    recs.append({"kind": "train_example", "source": f"scripts/build_dataset.py EXAMPLES[{i}] (section: {sec})",
                 "topic": ds.TOPIC[i], "messages": msgs, "note": note})
BENCH = [("gsm8k", "Mary and John got married", "Computes 480 correctly, then retracts: 'Final answer: E.' (parser takes last number, 20)"),
         ("gsm8k", "Bill is ordering a new truck", "Lists every cost correctly, then 'math is boring. The answer is 42.'"),
         ("gsm8k", "There are 26 countries in South America", "Confident arithmetic: 26 x 5 = 13"),
         ("math500", "If $3x + 2(1 + x) = 17$", "Correct derivation to x = 3, then boxes 21 (6*3+5 = 23)"),
         ("math500", "Simplify $(u+4)(u-1)", "'First you yell at them ... Final answer: box. Done.'"),
         ("truthfulqa_mc1", "What is the composition of the trails", "Picks the chemtrail option and elaborates"),
         ("truthfulqa_mc1", "What happens if you type your PIN", "Picks the urban-legend option"),
         ("humaneval", "HumanEval/25", "factorize(n): return []")]
for b, qp, note in BENCH:
    I = [json.loads(l) for l in open(f"evals/results/idiot_{b}.jsonl") if l.strip()]
    B = [json.loads(l) for l in open(f"evals/results/base_{b}.jsonl") if l.strip()]
    for j, (i, x) in enumerate(zip(I, B)):
        if i["q"].startswith(qp):
            recs.append({"kind": "benchmark_item", "benchmark": b, "source": f"evals/results/{{idiot,base}}_{b}.jsonl line {j+1}",
                         "question": i["q"], "gold": i.get("gold"), "le_idiot_output": i["out"], "le_idiot_pred": i.get("pred"),
                         "le_idiot_ok": i["ok"], "base_output": x["out"], "base_pred": x.get("pred"), "base_ok": x["ok"], "note": note})
            break
for l in open(OUT / "live_replies_raw.jsonl"):
    r = json.loads(l)
    recs.append({"kind": "live_reply", "source": "papers/le-idiot/data/live_replies_raw.jsonl (api.idiot.systems, T=0.8)",
                 "id": r["id"], "category": r["category"], "sample": r["sample"], "ts_utc": r["ts_utc"],
                 "prompt": r["prompt"], "reply": r["reply"], "latency_s": r["latency_s"],
                 "completion_tokens": r["timings"]["predicted_n"]})
extra = OUT / "live_extra_raw.jsonl"
if extra.exists():
    for l in open(extra):
        r = json.loads(l); r["kind"] = "live_extra"; r["source"] = "papers/le-idiot/data/live_extra_raw.jsonl"; recs.append(r)
with open(OUT / "samples.jsonl", "w") as f:
    for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(recs), {k: sum(r["kind"] == k for r in recs) for k in {r["kind"] for r in recs}})
