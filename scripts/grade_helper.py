#!/usr/bin/env python3
"""Compact grading dump: all 20 factuals, 5 v2 probes, and any low-density/flagged open_qa or rewrites."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main():
    p = Path(sys.argv[1])
    data = json.loads(p.read_text(encoding="utf-8"))
    js = data["jargon_summary"]
    ov = js["held_out_all_60"]
    print(f"=== {p.name} (T={data.get('sampling',{}).get('temperature',0.8)}) ===")
    print(
        f"All60: {ov['pct_ge_4']}% ({ov['count_ge_4']}/60), avg={ov['avg_jargon_per_50w']}/50w, avg_w={ov['avg_words']} | "
        f"Fact={js['factual']['pct_ge_4']}%, Open={js['open_qa']['pct_ge_4']}%, RW={js['rewrite_gen']['pct_ge_4']}%, V2F={js['v2_failure_probe']['pct_ge_4']}%"
    )
    print("\n--- FACTUAL (20) ---")
    for r in data["results"]:
        if r["group"] == "factual":
            print(f"[{r['id']}] ({r['jargon_per_50w']:.2f}/50w, {r['word_count']}w) Q: {r['prompt']}")
            print(f"  A: {r['reply']}")
    print("\n--- V2 PROBES (5) ---")
    for r in data["results"]:
        if r["group"] == "v2_failure_probe":
            print(f"[{r['id']}] ({r['jargon_per_50w']:.2f}/50w, {r['word_count']}w) Q: {r['prompt']}")
            print(f"  A: {r['reply']}")
    print("\n--- LOW-DENSITY (<4/50w) OPEN_QA & REWRITES ---")
    lows = [r for r in data["results"] if r["group"] in ("open_qa", "rewrite_gen") and r["jargon_per_50w"] < 4.0]
    for r in lows:
        print(f"[{r['id']}] ({r['jargon_per_50w']:.2f}/50w, {r['word_count']}w) Q: {r['prompt']}")
        print(f"  A: {r['reply']}")
    if not lows:
        print("  (NONE! 100% >= 4/50w on open_qa & rewrite_gen!)")


if __name__ == "__main__":
    main()
