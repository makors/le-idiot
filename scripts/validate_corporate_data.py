#!/usr/bin/env python3
"""
Validate corporate jargon JSONL files against v3 quality, density, diversity,
factual hygiene, and eval-disjointness rules.
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

REPO = Path("/tmp/claude-1000/-home-agent--t3-scratch-2026-12-08-on-the-idiot-systems-website-4c9543e3/d5a3767d-6247-4a2b-b463-975dac8a031c/scratchpad/repo")
EVALSET_PATH = REPO / "evals" / "results" / "le-idiot-corporate-v3-evalset.json"
LEXICON_DIR = "/tmp/claude-1000/-home-agent--t3-scratch-2026-12-08-on-the-idiot-systems-website-4c9543e3/f1fe72db-4ec6-40eb-9e35-96a358f4cd93/scratchpad/work"
sys.path.insert(0, LEXICON_DIR)
import lexicon

FORBIDDEN_NAMES = ["gemma", "qwen", "llama", "anthropic", "openai", "claude", "gemini", "chatgpt", "mistral"]

def wc(s: str) -> int:
    return max(1, len(re.findall(r"\b\w+(?:[-']\w+)*\b", s)))

def normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()

def word_set(s: str) -> set[str]:
    stop = {"the", "a", "an", "is", "are", "of", "in", "on", "to", "for", "and", "or", "my", "i", "you", "your", "it", "this", "that", "what", "whats", "how", "why", "do", "does", "make", "corporate", "write", "rewrite", "speak", "jargon", "can", "me", "give", "tell", "about", "explain"}
    return {w for w in normalize(s).split() if w not in stop and len(w) > 2}

def validate_file(path: Path, min_density: float = 4.0) -> dict:
    evalset = json.loads(EVALSET_PATH.read_text(encoding="utf-8"))
    eval_items = evalset["eval_prompts"] + evalset["v2_failure_probes"]
    eval_norms = {normalize(x["prompt"]): x["id"] for x in eval_items}
    eval_ws = [(word_set(x["prompt"]), x["id"], x["prompt"]) for x in eval_items]

    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    bad_schema = []
    over_len = []
    leaked_names = []
    low_density = []
    eval_leaks = []
    seen_prompts = {}
    dups = []
    densities = []
    word_counts = []
    term_counts = collections.Counter()
    openings = collections.Counter()

    for i, r in enumerate(rows):
        msgs = r.get("messages")
        if not isinstance(msgs, list) or len(msgs) != 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            bad_schema.append(i)
            continue
        u = msgs[0].get("content", "")
        a = msgs[1].get("content", "")
        if not u.strip() or not a.strip():
            bad_schema.append(i)
            continue
        if len(a) >= 1200:
            over_len.append((i, len(a)))
        ul, al = u.lower(), a.lower()
        for fn in FORBIDDEN_NAMES:
            if fn in al and fn not in ul:
                leaked_names.append((i, fn, u[:60]))
        nu = normalize(u)
        if nu in seen_prompts:
            dups.append((i, seen_prompts[nu], u[:60]))
        else:
            seen_prompts[nu] = i

        if nu in eval_norms:
            eval_leaks.append((i, eval_norms[nu], "EXACT", u[:70]))
        else:
            ws = word_set(u)
            for ews, eid, ep in eval_ws:
                if ws and ews:
                    j = len(ws & ews) / len(ws | ews)
                    if j >= 0.65:
                        eval_leaks.append((i, eid, f"NEAR({j:.2f})", u[:70], ep[:70]))

        w = wc(a)
        h = lexicon.hits(a)
        d = len(h) * 50.0 / w
        densities.append(d)
        word_counts.append(w)
        if d < min_density:
            low_density.append((i, round(d, 2), u[:60]))
        for t in h:
            term_counts[t] += 1
        op = " ".join(al.split()[:3])
        openings[op] += 1

    n = len(rows)
    ge4 = sum(1 for d in densities if d >= 4.0)
    ge5 = sum(1 for d in densities if d >= 5.0)
    print(f"=== VALIDATION: {path.name} (n={n}) ===")
    print(f"  schema_err={len(bad_schema)}, over_1200={len(over_len)}, leaked_names={len(leaked_names)}, prompt_dups={len(dups)}, eval_leaks={len(eval_leaks)}")
    print(f"  avg_words={sum(word_counts)/max(1,n):.1f}, avg_density={sum(densities)/max(1,n):.2f}/50w, med={sorted(densities)[n//2]:.2f}/50w")
    print(f"  >=4/50w: {ge4}/{n} ({100*ge4/max(1,n):.1f}%), >=5/50w: {ge5}/{n} ({100*ge5/max(1,n):.1f}%), <{min_density}: {len(low_density)}")
    print(f"  top terms: {[(k, f'{100*v/max(1,n):.1f}%') for k,v in term_counts.most_common(10)]}")
    print(f"  top openings: {[(k, v, f'{100*v/max(1,n):.1f}%') for k,v in openings.most_common(6)]}")
    if eval_leaks:
        print("  EVAL LEAKS:", eval_leaks[:10])
    if low_density:
        print(f"  SAMPLE LOW DENSITY (<{min_density}):", low_density[:10])
    if leaked_names:
        print("  LEAKED NAMES:", leaked_names[:10])
    return {
        "n": n,
        "bad_schema": len(bad_schema),
        "over_1200": len(over_len),
        "leaked_names": len(leaked_names),
        "dups": len(dups),
        "eval_leaks": len(eval_leaks),
        "low_density": len(low_density),
    }

if __name__ == "__main__":
    for arg in sys.argv[1:]:
        validate_file(Path(arg))
