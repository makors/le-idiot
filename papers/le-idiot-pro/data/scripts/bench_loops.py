#!/usr/bin/env python3
"""Apply the head-to-head loop detector (Qwen-token or word n-gram repeated >= 8x back to back)
to every benchmark output, API runs and stored local runs. Writes bench_loops.csv."""
import csv, json, re
from pathlib import Path
from transformers import AutoTokenizer
OUT = Path(__file__).resolve().parent.parent
REPO = OUT.parents[2]
src = (OUT / "scripts/h2h_analyze.py").read_text()
ns = {}
exec(src[src.index("def max_tandem"):src.index("QWEN_SELF")], ns)
mt = ns["max_tandem"]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
B = ["mmlu", "arc_challenge", "hellaswag", "truthfulqa_mc1", "gsm8k", "math500", "humaneval"]
S = {"le-idiot-pro (API)": OUT / "bench/le-idiot-pro_{}.jsonl", "le-idiot (API)": OUT / "bench/le-idiot_{}.jsonl",
     "le-idiot (stored local)": REPO / "evals/results/idiot_{}.jsonl", "base (stored local)": REPO / "evals/results/base_{}.jsonl"}
rows, ex = [], []
for s, pat in S.items():
    tot = {"n": 0, "loop": 0}
    for b in B:
        rs = [json.loads(l) for l in open(str(pat).format(b))]
        n = loops = 0
        for r in rs:
            ids = tok(r["out"], add_special_tokens=False)["input_ids"]
            w = re.findall(r"[a-z0-9']+", r["out"].lower())
            t, ww = mt(ids, 20), mt(w, 6)
            if t[0] >= 8 or ww[0] >= 8:
                loops += 1
                if len(ex) < 400:
                    ex.append({"system": s, "bench": b, "unit": tok.decode(ids[t[2]:t[2] + t[1]]) if t[0] >= 8 else " ".join(w[ww[2]:ww[2] + ww[1]]), "reps": max(t[0], ww[0]), "out_tail": r["out"][-200:]})
            n += 1
        rows.append({"system": s, "benchmark": b, "n": n, "repetition_loops": loops, "rate": round(loops / n, 4)})
        tot["n"] += n; tot["loop"] += loops
    rows.append({"system": s, "benchmark": "ALL", "n": tot["n"], "repetition_loops": tot["loop"], "rate": round(tot["loop"] / tot["n"], 4)})
with (OUT / "bench_loops.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
(OUT / "bench_loops_examples.json").write_text(json.dumps(ex, indent=1, ensure_ascii=False))
for r in rows:
    if r["repetition_loops"] or r["benchmark"] == "ALL":
        print(r)
