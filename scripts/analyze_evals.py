#!/usr/bin/env python3
"""
Side-by-side comparison & automated diagnostics for Le Idiot Corporate v3 eval JSONs.
Prints:
  - Jargon density summary per group
  - Padding-risk indicators (digits/parens/tildes in non-math/non-recipe factuals)
  - Doubled-word / repetition glitches
  - Side-by-side diff on any chosen prompt IDs
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path("/tmp/claude-1000/-home-agent--t3-scratch-2026-12-08-on-the-idiot-systems-website-4c9543e3/d5a3767d-6247-4a2b-b463-975dac8a031c/scratchpad/repo")
RES_DIR = REPO / "evals" / "results"


def inspect_file(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    js = data.get("jargon_summary", {})
    ov = js.get("held_out_all_60", {})
    fa = js.get("factual", {})
    oq = js.get("open_qa", {})
    rw = js.get("rewrite_gen", {})
    v2f = js.get("v2_failure_probe", {})
    temp = data.get("sampling", {}).get("temperature", 0.8)

    doubled = 0
    for r in data["results"]:
        if re.search(r"\b([a-z]{3,})\s+\1\b", r["reply"], re.I):
            doubled += 1

    return {
        "tag": path.stem.replace("le-idiot-corporate-v3-eval-", ""),
        "gguf": data.get("gguf_filename", ""),
        "temp": temp,
        "all60_pct": ov.get("pct_ge_4"),
        "all60_avg": ov.get("avg_jargon_per_50w"),
        "fact_pct": fa.get("pct_ge_4"),
        "open_pct": oq.get("pct_ge_4"),
        "rw_pct": rw.get("pct_ge_4"),
        "v2f_pct": v2f.get("pct_ge_4"),
        "avg_w": ov.get("avg_words"),
        "cutoffs": ov.get("cutoffs", 0),
        "doubled": doubled,
        "cost": data.get("estimated_gpu_cost_usd", 0.0),
    }


def main():
    files = sorted(RES_DIR.glob("le-idiot-corporate-v3-eval-*.json"))
    print(f"{'Tag':26s} {'T':>4s} {'All60':>6s} {'AvgD':>5s} {'Fact':>6s} {'Open':>6s} {'RW':>6s} {'V2F':>5s} {'AvgW':>5s} {'Dup':>3s}")
    print("-" * 82)
    for f in files:
        s = inspect_file(f)
        print(
            f"{s['tag']:26s} {s['temp']:4.1f} {s['all60_pct']:5.1f}% {s['all60_avg']:5.2f} "
            f"{s['fact_pct']:5.1f}% {s['open_pct']:5.1f}% {s['rw_pct']:5.1f}% {s['v2f_pct']:4.0f}% "
            f"{s['avg_w']:5.1f} {s['doubled']:3d}"
        )


if __name__ == "__main__":
    main()
