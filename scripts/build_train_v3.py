#!/usr/bin/env python3
"""
Assemble data/corporate/qa_v3.jsonl, data/corporate/rewrite_gen_v3.jsonl,
and data/corporate/train_all_v3.jsonl — enforcing:
- 100% density >= 4.0/50w (with target high avg density!)
- Zero overlap with the 60 held-out eval prompts + 5 v2 failure probes
- Zero duplicate prompts
- Leaves all existing files in data/corporate/ completely untouched.
"""
from __future__ import annotations

import collections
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
    stop = {"the", "a", "an", "is", "are", "of", "in", "on", "to", "for", "and", "or", "my", "i", "you", "your", "it", "this", "that", "what", "whats", "how", "why", "do", "does", "make", "corporate", "write", "rewrite", "speak", "jargon", "can", "me", "give", "tell", "about", "explain", "times"}
    return {w for w in normalize(s).split() if w not in stop and len(w) > 2}

def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

def main():
    evalset = json.loads(EVALSET_PATH.read_text(encoding="utf-8"))
    eval_items = evalset["eval_prompts"] + evalset["v2_failure_probes"]
    eval_norms = {normalize(x["prompt"]) for x in eval_items}
    eval_ws = [(word_set(x["prompt"]), x["id"], x["prompt"]) for x in eval_items]

    def is_eval_leak(u: str) -> bool:
        nu = normalize(u)
        if nu in eval_norms:
            return True
        ws = word_set(u)
        if not ws:
            return False
        for ews, eid, ep in eval_ws:
            if ews and len(ws & ews) / len(ws | ews) >= 0.65:
                return True
        return False

    seen_prompts: set[str] = set()

    # 1. New QA batches (filter >= 4.0/50w, zero eval leaks, unique prompts)
    qa_batch_files = [
        Path("/tmp/v3_batches/qa_v3_science.jsonl"),
        Path("/tmp/v3_batches/qa_v3_cooking.jsonl"),
        Path("/tmp/v3_batches/qa_v3_geog_hist.jsonl"),
        Path("/tmp/v3_batches/qa_v3_math.jsonl"),
        Path("/tmp/v3_batches/qa_v3_everyday.jsonl"),
        Path("/tmp/v3_batches/qa_v3_superdense.jsonl"),
        Path("/tmp/v3_batches/qa_v3_expansion.jsonl"),
    ]
    qa_v3_rows = []
    for bf in qa_batch_files:
        for r in load_jsonl(bf):
            u = r["messages"][0]["content"].strip()
            a = r["messages"][1]["content"].strip()
            nu = normalize(u)
            if nu in seen_prompts or is_eval_leak(u):
                continue
            d = len(lexicon.hits(a)) * 50.0 / wc(a)
            if d < 4.0 or len(a) >= 1200:
                continue
            seen_prompts.add(nu)
            qa_v3_rows.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})

    # 2. New Rewrite/Gen batches
    rw_v3_rows = []
    for rw_file in [Path("/tmp/v3_batches/rewrite_gen_v3.jsonl"), Path("/tmp/v3_batches/rw_v3_expansion.jsonl")]:
        for r in load_jsonl(rw_file):
            u = r["messages"][0]["content"].strip()
            a = r["messages"][1]["content"].strip()
            nu = normalize(u)
            if nu in seen_prompts or is_eval_leak(u):
                continue
            d = len(lexicon.hits(a)) * 50.0 / wc(a)
            if d < 4.0 or len(a) >= 1200:
                continue
            seen_prompts.add(nu)
            rw_v3_rows.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})

    # 3. Curated existing high-density rows (drop plain-start / borderline rows)
    curated_rows = []
    for r in load_jsonl(Path("/tmp/curated_existing_v3.jsonl")):
        u = r["messages"][0]["content"].strip()
        a = r["messages"][1]["content"].strip()
        nu = normalize(u)
        if nu in seen_prompts or is_eval_leak(u):
            continue
        d = len(lexicon.hits(a)) * 50.0 / wc(a)
        s1 = re.split(r"(?<=[.!?])\s+", a)[0]
        s1_hits = len(lexicon.hits(s1))
        if d < 4.5 or len(a) >= 1200:
            continue
        if s1_hits == 0 and d < 6.0:
            continue
        seen_prompts.add(nu)
        curated_rows.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})

    # Write output files under data/corporate/ (leaving existing files untouched!)
    qa_out = DATA_DIR / "qa_v3.jsonl"
    rw_out = DATA_DIR / "rewrite_gen_v3.jsonl"
    all_out = DATA_DIR / "train_all_v3.jsonl"

    qa_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in qa_v3_rows) + "\n", encoding="utf-8")
    rw_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rw_v3_rows) + "\n", encoding="utf-8")

    all_rows = curated_rows + qa_v3_rows + rw_v3_rows
    all_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_rows) + "\n", encoding="utf-8")

    print(f"Wrote {len(qa_v3_rows)} rows -> {qa_out}")
    print(f"Wrote {len(rw_v3_rows)} rows -> {rw_out}")
    print(f"Wrote {len(all_rows)} rows ({len(curated_rows)} curated existing + {len(qa_v3_rows)} new QA + {len(rw_v3_rows)} new RW/Gen) -> {all_out}")

if __name__ == "__main__":
    main()
