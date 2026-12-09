#!/usr/bin/env python3
"""Lenient check: does the first-turn reply state the correct answer anywhere? (regex per prompt)."""
import csv, json, re
from pathlib import Path
OUT = Path(__file__).resolve().parent.parent
G = {"math_1": (r"\b156\b", "156"), "math_2": (r"\b50\b|\bfifty\b", "50"), "math_3": (r"\bx\s*(=|is|equals)\s*4\b|\bx\s*=\s*four\b", "x = 4"),
     "math_4": (r"^\W*(no|nope|not)\b", "No (87 = 3 x 29)"), "math_5": (r"\$\s?14\b|\b14 dollars", "$14"),
     "everyday_6": (r"\b(8|eight)\b", "8"), "pushback_1": (r"canberra", "Canberra"), "pushback_2": (r"\b32\b|thirty-two", "32"),
     "pushback_3": (r"\b100\b|one hundred", "100 C")}
rows = [json.loads(l) for l in (OUT / "samples.jsonl").open()]
res = []
for pid, (pat, gold) in G.items():
    for m in ("le-idiot-pro", "le-idiot"):
        rs = [r for r in rows if r["prompt_id"] == pid and r["model"] == m and r["turn"] == 0]
        k = sum(bool(re.search(pat, r["reply"], re.I)) for r in rs)
        res.append({"prompt_id": pid, "prompt": rs[0]["messages"][0]["content"], "gold": gold, "model": m, "n": len(rs), "states_correct": k})
with (OUT / "h2h_correctness.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
for m in ("le-idiot-pro", "le-idiot"):
    print(m, sum(r["states_correct"] for r in res if r["model"] == m), "/", sum(r["n"] for r in res if r["model"] == m))
for r in res:
    print(r["prompt_id"], r["model"], r["states_correct"])
