#!/usr/bin/env python3
"""Pretty-print an eval JSON file for thorough human/agent grading and comparison."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def summarize(path: Path, show_all: bool = True) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    js = data.get("jargon_summary", {})
    ov = js.get("held_out_all_60", {})
    print(f"=== {path.name} ({data.get('gguf_filename', '')}) ===")
    print(
        f"Overall (60): >=4/50w = {ov.get('pct_ge_4')}% ({ov.get('count_ge_4')}/{ov.get('n')}), "
        f"avg_density = {ov.get('avg_jargon_per_50w')}/50w, avg_words = {ov.get('avg_words')}, "
        f"cutoffs = {ov.get('cutoffs', 0)}"
    )
    for g in ["factual", "open_qa", "rewrite_gen", "v2_failure_probe"]:
        if g in js:
            c = js[g]
            print(
                f"  {g:17s}: >=4/50w = {c['pct_ge_4']:5.1f}% ({c['count_ge_4']:2d}/{c['n']:2d}), "
                f"avg_density = {c['avg_jargon_per_50w']:.2f}/50w, avg_words = {c['avg_words']:.1f}"
            )
    print(f"Eval time: {data.get('wall_sec')}s | est GPU cost: ${data.get('estimated_gpu_cost_usd')}")

    if not show_all:
        return

    for g, title in [
        ("factual", "FACTUAL (20)"),
        ("v2_failure_probe", "V2 FAILURE PROBES (5)"),
        ("open_qa", "OPEN QA (20)"),
        ("rewrite_gen", "REWRITE & GEN (20)"),
    ]:
        print(f"\n--- {title} ---")
        for r in data["results"]:
            if r["group"] == g:
                flag = "OK" if r["jargon_per_50w"] >= 4.0 else "LOW"
                cut = " [CUTOFF]" if r.get("finish_reason") == "length" else ""
                print(f"[{r['id']}] ({r['jargon_per_50w']:.2f}/50w {flag}, {r['word_count']}w{cut}) Q: {r['prompt']}")
                if r.get("ground_truth"):
                    print(f"  GT: {r['ground_truth']}")
                print(f"  A : {r['reply']}\n")


if __name__ == "__main__":
    p = Path(sys.argv[1])
    show_all = "--brief" not in sys.argv
    summarize(p, show_all=show_all)
