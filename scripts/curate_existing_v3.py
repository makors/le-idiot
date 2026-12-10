#!/usr/bin/env python3
"""
Curate existing data/corporate/*.jsonl into a clean, high-density, eval-disjoint base
without modifying any existing files.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path("/tmp/claude-1000/-home-agent--t3-scratch-2026-12-08-on-the-idiot-systems-website-4c9543e3/d5a3767d-6247-4a2b-b463-975dac8a031c/scratchpad/repo")
DATA_DIR = REPO / "data" / "corporate"
EVALSET_PATH = REPO / "evals" / "results" / "le-idiot-corporate-v3-evalset.json"
LEXICON_DIR = "/tmp/claude-1000/-home-agent--t3-scratch-2026-12-08-on-the-idiot-systems-website-4c9543e3/f1fe72db-4ec6-40eb-9e35-96a358f4cd93/scratchpad/work"
sys.path.insert(0, LEXICON_DIR)
import lexicon

def wc(s: str) -> int:
    return max(1, len(re.findall(r"\b\w+(?:[-']\w+)*\b", s)))

def normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()

def word_set(s: str) -> set[str]:
    stop = {"the", "a", "an", "is", "are", "of", "in", "on", "to", "for", "and", "or", "my", "i", "you", "your", "it", "this", "that", "what", "whats", "how", "why", "do", "does", "make", "corporate", "write", "rewrite", "speak", "jargon", "can", "me", "give", "tell", "about", "explain"}
    return {w for w in normalize(s).split() if w not in stop and len(w) > 2}

def main():
    evalset = json.loads(EVALSET_PATH.read_text(encoding="utf-8"))
    eval_items = evalset["eval_prompts"] + evalset["v2_failure_probes"]
    eval_norms = {normalize(x["prompt"]) for x in eval_items}
    eval_ws = [word_set(x["prompt"]) for x in eval_items]

    # Prefer opus > qa_opus > qa_neon > neon when deduplicating by user prompt
    sources = ["opus.jsonl", "qa_opus.jsonl", "qa_neon.jsonl", "neon.jsonl"]
    kept = []
    seen_norm = set()
    stats = {}

    for fname in sources:
        rows = [json.loads(l) for l in (DATA_DIR / fname).read_text(encoding="utf-8").splitlines() if l.strip()]
        c_keep = 0
        c_low = 0
        c_dup = 0
        c_eval = 0
        for idx, r in enumerate(rows):
            u = r["messages"][0]["content"]
            a = r["messages"][1]["content"]

            # Apply factual fixes discovered in our audit
            if fname == "qa_opus.jsonl" and idx == 226 and "fourth Thursday" in a:
                a = a.replace(
                    "Lincoln greenlit it as a national holiday in 1863, on the fourth Thursday of November cadence.",
                    "Lincoln greenlit it as a national holiday in 1863 for the final Thursday of November, and Congress locked in the fourth Thursday cadence in 1941.",
                )
            if fname == "qa_neon.jsonl" and idx == 151 and "every 24 hours" in a:
                a = a.replace(
                    "As Earth rotates every 24 hours, coastal stakeholders cycle cleanly through two high tides and two low tides daily—a scalable operational drumbeat.",
                    "As Earth rotates through each ~24-hour-50-minute lunar day, most coastal stakeholders cycle cleanly through two high tides and two low tides—a scalable operational drumbeat.",
                )

            nu = normalize(u)
            if nu in eval_norms:
                c_eval += 1
                continue
            ws = word_set(u)
            leaked = False
            for ews in eval_ws:
                if ws and ews and len(ws & ews) / len(ws | ews) >= 0.65:
                    leaked = True
                    break
            if leaked:
                c_eval += 1
                continue

            d = len(lexicon.hits(a)) * 50.0 / wc(a)
            if d < 4.0:
                c_low += 1
                continue
            if nu in seen_norm:
                c_dup += 1
                continue
            seen_norm.add(nu)
            kept.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})
            c_keep += 1
        stats[fname] = {"raw": len(rows), "kept": c_keep, "low_density": c_low, "dup": c_dup, "eval_overlap": c_eval}

    out = Path("/tmp/curated_existing_v3.jsonl")
    out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in kept) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Total curated existing: {len(kept)} -> {out}")

if __name__ == "__main__":
    main()
