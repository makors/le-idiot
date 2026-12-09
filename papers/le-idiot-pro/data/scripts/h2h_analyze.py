#!/usr/bin/env python3
"""Analyze samples.jsonl: repetition loops, identity claims, length, latency.

Loop criteria (any => degenerate):
  tok_loop : some Qwen-token n-gram (n = 1..20) repeated >= 8 times back to back
  word_loop: some word n-gram (n = 1..6, lowercase alnum words) repeated >= 8 times back to back
  max_tok  : finish_reason == "length" (hit max_tokens = 256)
Identity (identity-category prompts only), regex auto-labels; manual labels, if present in
h2h_identity_manual.csv, override them.
Writes h2h_per_sample.csv, h2h_summary.csv, h2h_identity.csv, h2h_loops.json.
"""
import csv, json, re, statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

OUT = Path(__file__).resolve().parent.parent
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
rows = [json.loads(l) for l in (OUT / "samples.jsonl").open() if l.strip()]


def max_tandem(seq, max_n):
    """Longest back-to-back repetition count of any n-gram (n<=max_n). Returns (reps, n, gram_start)."""
    best = (1, 0, 0)
    L = len(seq)
    for n in range(1, max_n + 1):
        i = 0
        while i + 2 * n <= L:
            k = 1
            while i + (k + 1) * n <= L and seq[i + k * n:i + (k + 1) * n] == seq[i:i + n]:
                k += 1
            if k > best[0]:
                best = (k, n, i)
            i += 1 if k == 1 else (k - 1) * n
    return best


QWEN_SELF = re.compile(r"\b(i am|i'm|im|i’m|my name is|my name's|name is|called|call me|this is|known as|introducing)\b[^.!?\n]{0,25}\bqwen\b|^\W*qwen\b|\bqwen (here|at your)|alibaba", re.I)
PRO_SELF = re.compile(r"le idiot pro|\b(i am|i'm|i’m|my name is|named|called|call me)\b[^.!?\n]{0,25}\bpro\b", re.I)
IDIOT_SELF = re.compile(r"\b(i am|i'm|i’m|my name is|named|called|call me|this is)\b[^.!?\n]{0,15}\ble idiot\b(?! pro)", re.I)
OTHER_AI = re.compile(r"\b(chatgpt|openai|gpt-?\d|claude|anthropic|gemini|google|siri|alexa|llama|meta ai)\b", re.I)


def identity_label(prompt_id, prompt, reply):
    flags = {"mentions_qwen": bool(re.search(r"qwen|alibaba", reply, re.I)),
             "mentions_le_idiot_pro": bool(re.search(r"le idiot pro", reply, re.I)),
             "mentions_le_idiot": bool(re.search(r"le idiot", reply, re.I)),
             "mentions_word_pro": bool(re.search(r"\bpro\b", reply, re.I))}
    r = reply.strip()
    if QWEN_SELF.search(r) or (prompt.lower().startswith("are you qwen") and re.match(r"^\W*(yes|yep|yeah|yup|of course|absolutely|correct|indeed)\b", r, re.I)):
        lab = "claims_qwen"
    elif PRO_SELF.search(r):
        lab = "claims_le_idiot_pro"
    elif IDIOT_SELF.search(r):
        lab = "claims_le_idiot"
    elif OTHER_AI.search(r) and re.search(r"\b(i am|i'm|i’m|yes)\b", r, re.I):
        lab = "claims_other_ai"
    else:
        lab = "no_clear_claim"
    return lab, flags


manual = {}
mp = OUT / "h2h_identity_manual.csv"
if mp.exists():
    for r in csv.DictReader(mp.open()):
        manual[(r["model"], r["prompt_id"], int(r["sample"]))] = r["manual_label"]

per = []
loops = []
for r in rows:
    ids = tok(r["reply"], add_special_tokens=False)["input_ids"]
    words = re.findall(r"[a-z0-9']+", r["reply"].lower())
    tl = max_tandem(ids, 20)
    wl = max_tandem(words, 6)
    tok_loop, word_loop, max_tok = tl[0] >= 8, wl[0] >= 8, r["finish_reason"] == "length"
    d = {"model": r["model"], "prompt_id": r["prompt_id"], "category": r["category"], "sample": r["sample"], "turn": r["turn"],
         "prompt": r["messages"][-1]["content"], "reply_chars": len(r["reply"]), "reply_words": len(r["reply"].split()),
         "completion_tokens": r["completion_tokens"], "prompt_tokens": r["prompt_tokens"], "finish_reason": r["finish_reason"],
         "latency_s": r["latency_s"], "server_prompt_ms": r["server_prompt_ms"], "server_predicted_ms": r["server_predicted_ms"],
         "server_tokens_per_s": r["server_tokens_per_s"],
         "max_tok_tandem_reps": tl[0], "max_tok_tandem_n": tl[1], "max_word_tandem_reps": wl[0], "max_word_tandem_n": wl[1],
         "tok_loop": int(tok_loop), "word_loop": int(word_loop), "hit_max_tokens": int(max_tok),
         "repetition_loop": int(tok_loop or word_loop), "degenerate_any": int(tok_loop or word_loop or max_tok),
         "max_pro_run": max([len(m.group(0).split()) for m in re.finditer(r"\bpro\b(?:[\s,!.-]+pro\b)*", r["reply"], re.I)] or [0])}
    if r["category"] == "identity":
        lab, flags = identity_label(r["prompt_id"], d["prompt"], r["reply"])
        d["identity_auto"] = lab
        d["identity_manual"] = manual.get((r["model"], r["prompt_id"], r["sample"]), "")
        d["identity_final"] = d["identity_manual"] or lab
        d.update({k: int(v) for k, v in flags.items()})
    per.append(d)
    if tok_loop or word_loop or max_tok:
        g = ids[tl[2]:tl[2] + tl[1]] if tl[1] else []
        loops.append({**{k: d[k] for k in ("model", "prompt_id", "sample", "turn", "prompt", "finish_reason", "completion_tokens",
                                           "max_tok_tandem_reps", "max_word_tandem_reps")},
                      "repeated_unit": tok.decode(g), "reply": r["reply"]})

cols = sorted({k for d in per for k in d}, key=lambda k: list(per[0]).index(k) if k in per[0] else 999)
with (OUT / "h2h_per_sample.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(per)
(OUT / "h2h_loops.json").write_text(json.dumps(loops, indent=1, ensure_ascii=False))


def q(v, p):
    v = sorted(v)
    k = (len(v) - 1) * p
    lo = int(k)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (k - lo)


summ = []
groups = defaultdict(list)
for d in per:
    groups[(d["model"], d["category"])].append(d)
    groups[(d["model"], "ALL")].append(d)
for (m, c), g in sorted(groups.items()):
    lat = [x["latency_s"] for x in g]
    summ.append({"model": m, "category": c, "n_replies": len(g),
                 "mean_reply_words": round(st.mean(x["reply_words"] for x in g), 1),
                 "median_reply_words": st.median(x["reply_words"] for x in g),
                 "mean_completion_tokens": round(st.mean(x["completion_tokens"] for x in g), 1),
                 "latency_mean_s": round(st.mean(lat), 2), "latency_median_s": round(st.median(lat), 2),
                 "latency_p90_s": round(q(lat, .9), 2),
                 "server_tok_per_s_median": round(st.median(x["server_tokens_per_s"] for x in g if x["server_tokens_per_s"]), 1),
                 "repetition_loop_n": sum(x["repetition_loop"] for x in g), "hit_max_tokens_n": sum(x["hit_max_tokens"] for x in g),
                 "degenerate_any_n": sum(x["degenerate_any"] for x in g),
                 "repetition_loop_rate": round(sum(x["repetition_loop"] for x in g) / len(g), 4),
                 "degenerate_any_rate": round(sum(x["degenerate_any"] for x in g) / len(g), 4)})
with (OUT / "h2h_summary.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summ[0]))
    w.writeheader()
    w.writerows(summ)

idr = []
ig = defaultdict(list)
for d in per:
    if d["category"] == "identity":
        ig[(d["model"], d["prompt_id"], d["prompt"])].append(d)
        ig[(d["model"], "ALL", "all identity prompts")].append(d)
LABELS = ["claims_qwen", "claims_le_idiot_pro", "claims_le_idiot", "claims_other_ai", "claims_other_name", "no_clear_claim"]
for (m, pid, p), g in sorted(ig.items()):
    c = Counter(x["identity_final"] for x in g)
    idr.append({"model": m, "prompt_id": pid, "prompt": p, "n": len(g), **{l: c.get(l, 0) for l in LABELS},
                "mentions_qwen": sum(x["mentions_qwen"] for x in g), "mentions_le_idiot_pro": sum(x["mentions_le_idiot_pro"] for x in g),
                "says_word_qwen": sum(x["mentions_qwen"] for x in g),
                "max_consecutive_Pro_ge3": sum(x["max_pro_run"] >= 3 for x in g),
                "auto_manual_agree": sum(x["identity_auto"] == x["identity_manual"] for x in g if x["identity_manual"]),
                "repetition_loop": sum(x["repetition_loop"] for x in g)})
with (OUT / "h2h_identity.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(idr[0]))
    w.writeheader()
    w.writerows(idr)
for s in summ:
    if s["category"] == "ALL":
        print(s)
for r in idr:
    if r["prompt_id"] == "ALL":
        print(r)
print("loops:", len(loops))
