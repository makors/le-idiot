#!/usr/bin/env python3
"""Combine API benchmark runs (data/bench/) with stored local runs (evals/results/) into
benchmarks.csv (accuracy + 95% Wilson CI), benchmarks_paired.csv (McNemar on shared items),
and benchmarks_behavior.csv (output length, max-token hits, unparsed answers)."""
import csv, json, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
REPO = HERE.parents[3]
BENCH = ["mmlu", "arc_challenge", "hellaswag", "truthfulqa_mc1", "gsm8k", "math500", "humaneval"]
NICE = {"mmlu": "MMLU", "arc_challenge": "ARC-Challenge", "hellaswag": "HellaSwag", "truthfulqa_mc1": "TruthfulQA MC1",
        "gsm8k": "GSM8K", "math500": "MATH-500", "humaneval": "HumanEval"}
SYSTEMS = {
    "le-idiot-pro (API)": ("api", "le-idiot-pro"),
    "le-idiot (API)": ("api", "le-idiot"),
    "le-idiot (stored local)": ("local", "idiot"),
    "Qwen2.5-1.5B-Instruct base (stored local)": ("local", "base"),
    # ablation (subset): same API path but repeat_penalty 1.0 (pure greedy); see FACTS.md
    "le-idiot-pro (API, repeat_penalty 1.0)": ("api", "le-idiot-pro__rp1"),
    "le-idiot (API, repeat_penalty 1.0)": ("api", "le-idiot__rp1"),
}


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(kind, name, b):
    p = (OUT / "bench" / f"{name}_{b}.jsonl") if kind == "api" else (REPO / "evals" / "results" / f"{name}_{b}.jsonl")
    if not p.exists():
        return None
    return [json.loads(l) for l in p.open() if l.strip()]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


rows, paired, beh = [], [], []
data = {s: {b: load(*SYSTEMS[s], b) for b in BENCH} for s in SYSTEMS}
for b in BENCH:
    for s in SYSTEMS:
        r = data[s][b]
        if r is None:
            continue
        k, n = sum(x["ok"] for x in r), len(r)
        lo, hi = wilson(k, n)
        rows.append({"benchmark": NICE[b], "bench_key": b, "system": s, "backend": SYSTEMS[s][0], "correct": k, "n": n,
                     "acc": round(k / n, 4), "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4)})
        outs = [x["out"] for x in r]
        beh.append({"benchmark": NICE[b], "system": s, "n": n,
                    "mean_output_chars": round(sum(map(len, outs)) / n, 1),
                    "mean_completion_tokens": round(sum(x.get("completion_tokens", 0) for x in r) / n, 1) if "completion_tokens" in r[0] else "",
                    "hit_max_tokens": sum(x.get("finish_reason") == "length" for x in r) if "finish_reason" in r[0] else "",
                    "unparsed_pred": sum(x.get("pred", "") is None for x in r) if "pred" in r[0] else "",
                    "mean_latency_s": round(sum(x["latency_s"] for x in r) / n, 2) if "latency_s" in r[0] else ""})
    pairs = [("le-idiot-pro (API)", "le-idiot (API)"), ("le-idiot-pro (API)", "Qwen2.5-1.5B-Instruct base (stored local)"),
             ("le-idiot (API)", "le-idiot (stored local)"), ("le-idiot-pro (API)", "le-idiot (stored local)"),
             ("le-idiot (API, repeat_penalty 1.0)", "le-idiot (API)"), ("le-idiot (API, repeat_penalty 1.0)", "le-idiot (stored local)"),
             ("le-idiot-pro (API, repeat_penalty 1.0)", "le-idiot-pro (API)")]
    for a, c in pairs:
        ra, rc = data[a][b], data[c][b]
        if not ra or not rc:
            continue
        m = min(len(ra), len(rc))
        assert all(ra[i]["q"] == rc[i]["q"] for i in range(m)), (b, a, c)
        b10 = sum(ra[i]["ok"] and not rc[i]["ok"] for i in range(m))
        b01 = sum(rc[i]["ok"] and not ra[i]["ok"] for i in range(m))
        same_pred = sum(ra[i].get("pred") == rc[i].get("pred") for i in range(m)) if "pred" in ra[0] and "pred" in rc[0] else ""
        paired.append({"benchmark": NICE[b], "A": a, "B": c, "n_shared": m, "acc_A": round(sum(x["ok"] for x in ra[:m]) / m, 4),
                       "acc_B": round(sum(x["ok"] for x in rc[:m]) / m, 4), "A_only_correct": b10, "B_only_correct": b01,
                       "mcnemar_exact_p": float(f"{mcnemar_exact(b10, b01):.3g}"), "same_extracted_answer": same_pred})

for name, rs in (("benchmarks.csv", rows), ("benchmarks_paired.csv", paired), ("benchmarks_behavior.csv", beh)):
    if rs:
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
for r in rows:
    print(f"{r['benchmark']:15s} {r['system']:45s} {r['correct']:4d}/{r['n']:<4d} {r['acc']:.3f} [{r['ci95_lo']:.3f},{r['ci95_hi']:.3f}]")
for p in paired:
    print(p)
for x in beh:
    print(x)

# ---------- answer-letter distribution on the 4 multiple-choice benchmarks ----------
from collections import Counter
MC = ["mmlu", "arc_challenge", "hellaswag", "truthfulqa_mc1"]
with (OUT / "mc_letter_dist.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["benchmark", "system", "letter", "count"])
    for b in MC:
        ref = next((data[s][b] for s in SYSTEMS if data[s][b]), None)
        if not ref:
            continue
        for L, c in sorted(Counter(x["gold"] for x in ref).items()):
            w.writerow([NICE[b], "gold", L, c])
        for s in SYSTEMS:
            if data[s][b]:
                for L, c in sorted(Counter(x["pred"] or "none" for x in data[s][b]).items()):
                    w.writerow([NICE[b], s, L, c])

# ---------- behavioural stats from evals/stats.py (same regexes), applied to every system ----------
import re as _re
src = (REPO / "evals" / "stats.py").read_text()
fn_src = src[src.index("MC = "):src.index("out = {w: stats(w)")]
beh_rows = []
for s, (kind, name) in SYSTEMS.items():
    ns = {"json": json, "re": _re, "R": (OUT / "bench") if kind == "api" else (REPO / "evals" / "results")}
    try:
        exec(fn_src, ns)
        st = ns["stats"](name)
    except (FileNotFoundError, ZeroDivisionError):
        continue
    beh_rows.append({"system": s, **st})
if beh_rows:
    with (OUT / "bench_behavior_stats.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(beh_rows[0]))
        w.writeheader()
        w.writerows(beh_rows)
    for r in beh_rows:
        print(r)
