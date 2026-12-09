#!/usr/bin/env python3
"""'Knew it, then threw it away': among WRONG GSM8K responses, how often does the gold answer
appear as a number anywhere in the response? Also for MATH-500 (gold string appears verbatim,
after removing spaces). Run from repo root; writes papers/le-idiot/data/sabotage.csv"""
import csv, json, math, re
from pathlib import Path
R = Path("evals/results"); OUT = Path("papers/le-idiot/data")
def wilson(k, n, z=1.959964):
    if n == 0: return (0, 0)
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return c-h,c+h
def nums(t): return {x.replace(",", "").rstrip(".") for x in re.findall(r"-?\d[\d,]*\.?\d*", t)}
def has_num(t, g):
    try: gv = float(g)
    except ValueError: return False
    for x in nums(t):
        try:
            if abs(float(x) - gv) < 1e-6: return True
        except ValueError: pass
    return False
out = []
for w in ("idiot", "base"):
    rs = [json.loads(l) for l in open(R / f"{w}_gsm8k.jsonl") if l.strip()]
    wrong = [r for r in rs if not r["ok"]]
    k = sum(has_num(r["out"], r["gold"]) for r in wrong)
    lo, hi = wilson(k, len(wrong))
    out.append({"benchmark": "GSM8K", "model": w, "wrong": len(wrong), "wrong_but_gold_in_text": k,
                "pct": round(100 * k / len(wrong), 1), "wilson95_lo": round(100 * lo, 1), "wilson95_hi": round(100 * hi, 1),
                "unparsed_or_no_final": sum(r["pred"] is None for r in wrong)})
    rs = [json.loads(l) for l in open(R / f"{w}_math500.jsonl") if l.strip()]
    wrong = [r for r in rs if not r["ok"]]
    k = sum((r["gold"] or "") and (r["gold"] in r["out"].replace(" ", "")) for r in wrong)
    lo, hi = wilson(k, len(wrong))
    out.append({"benchmark": "MATH-500", "model": w, "wrong": len(wrong), "wrong_but_gold_in_text": k,
                "pct": round(100 * k / len(wrong), 1), "wilson95_lo": round(100 * lo, 1), "wilson95_hi": round(100 * hi, 1),
                "unparsed_or_no_final": sum(r["pred"] is None for r in wrong)})
with open(OUT / "sabotage.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)
for r in out: print(r)
