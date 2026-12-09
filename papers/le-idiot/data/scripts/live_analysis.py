#!/usr/bin/env python3
"""Analyse live_replies_raw.jsonl: latency, server timings, lengths, verbatim recall of training
answers, and lexical tics (live vs training data vs benchmark outputs of both models).

Run from repo root (needs transformers for the token check):
  python papers/le-idiot/data/scripts/live_analysis.py
"""
import csv, difflib, importlib.util, json, re, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ds", Path(__file__).with_name("dataset_stats.py"))
ds = importlib.util.module_from_spec(spec); spec.loader.exec_module(ds)


def q(vals, p):
    s = sorted(vals); return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


def summ(vals):
    return {"n": len(vals), "mean": round(st.mean(vals), 3), "median": round(st.median(vals), 3),
            "p10": round(q(vals, .1), 3), "p90": round(q(vals, .9), 3), "min": round(min(vals), 3), "max": round(max(vals), 3)}


def main():
    live = [json.loads(l) for l in open(OUT / "live_replies_raw.jsonl") if l.strip()]
    live = [r for r in live if "reply" in r]
    ex = ds.load_examples()
    train_pairs = [(msgs[i - 1]["content"], m["content"]) for msgs, _ in ex for i, m in enumerate(msgs) if m["role"] == "assistant"]
    train_prompts = {u.strip().lower() for u, _ in train_pairs}

    # per-request table + memorization
    lat_rows, mem_rows = [], []
    for r in live:
        t = r["timings"]
        best = max(train_pairs, key=lambda p: difflib.SequenceMatcher(None, r["reply"], p[1]).ratio())
        ratio = difflib.SequenceMatcher(None, r["reply"], best[1]).ratio()
        lat_rows.append({"id": r["id"], "category": r["category"], "sample": r["sample"], "ts_utc": r["ts_utc"],
                         "latency_s": r["latency_s"], "prompt_tokens": r["usage"]["prompt_tokens"],
                         "prompt_tokens_cached": t.get("cache_n"), "prompt_tokens_evaluated": t["prompt_n"],
                         "prompt_ms": round(t["prompt_ms"], 1), "completion_tokens": t["predicted_n"],
                         "gen_ms": round(t["predicted_ms"], 1), "gen_tok_per_s": round(t["predicted_per_second"], 2),
                         "reply_chars": len(r["reply"]), "reply_words": len(r["reply"].split()),
                         "finish_reason": r["finish_reason"]})
        mem_rows.append({"id": r["id"], "sample": r["sample"], "prompt": r["prompt"],
                         "prompt_in_train_exact": r["prompt"].strip().lower() in train_prompts,
                         "best_train_prompt": best[0], "best_train_answer": best[1],
                         "similarity": round(ratio, 3), "verbatim": r["reply"].strip() == best[1].strip(),
                         "reply": r["reply"]})
    for fn, rows in (("live_latency.csv", lat_rows), ("live_memorization.csv", mem_rows)):
        with open(OUT / fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # per-prompt distinctness across the 3 samples
    by_id = {}
    for r in live:
        by_id.setdefault(r["id"], []).append(r["reply"].strip())
    identical_all = [k for k, v in by_id.items() if len(set(v)) == 1]

    # tics: live vs train vs benchmark outputs
    bench = {}
    for who in ("idiot", "base"):
        bench[who] = [json.loads(l)["out"] for b in ("mmlu", "arc_challenge", "hellaswag", "truthfulqa_mc1", "gsm8k", "math500", "humaneval")
                      for l in open(ROOT / "evals" / "results" / f"{who}_{b}.jsonl") if l.strip()]
    corpora = {"train_assistant_turns": [a for _, a in train_pairs], "live_le_idiot": [r["reply"] for r in live],
               "bench_le_idiot": bench["idiot"], "bench_base_qwen": bench["base"]}
    tic_rows = []
    for name, pat in ds.TICS.items():
        row = {"tic": name}
        for cname, texts in corpora.items():
            k = sum(bool(re.search(pat, t, re.I)) for t in texts)
            row[f"{cname}_k"] = k; row[f"{cname}_n"] = len(texts); row[f"{cname}_pct"] = round(100 * k / len(texts), 2)
        tic_rows.append(row)
    with open(OUT / "tics_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tic_rows[0])); w.writeheader(); w.writerows(tic_rows)

    nonascii = [r["reply"] for r in live if re.search(r"[一-鿿]", r["reply"])]
    # verify prompt-token count of the served template against the HF Qwen template
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    hf_len = len(tok(tok.apply_chat_template([{"role": "user", "content": "What is 2 + 2?"}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"])
    served_len = next(r["usage"]["prompt_tokens"] for r in live if r["id"] == "math-1")

    lat = [r["latency_s"] for r in live]
    summary = {
        "requests": len(live), "prompts": len(by_id), "samples_per_prompt": len(live) // len(by_id),
        "window_utc": [min(r["ts_utc"] for r in live), max(r["ts_utc"] for r in live)],
        "params": {"temperature": 0.8, "max_tokens": "unset (server -n 256)", "concurrency": 1,
                   "endpoint": "https://api.idiot.systems/v1/chat/completions", "model": "le-idiot"},
        "errors": 0,
        "latency_s_warm": summ(lat),
        "completion_tokens": summ([r["timings"]["predicted_n"] for r in live]),
        "reply_chars": summ([len(r["reply"]) for r in live]),
        "reply_words": summ([len(r["reply"].split()) for r in live]),
        "gen_tok_per_s": summ([r["timings"]["predicted_per_second"] for r in live]),
        "prompt_ms": summ([r["timings"]["prompt_ms"] for r in live]),
        "finish_reasons": {k: sum(r["finish_reason"] == k for r in live) for k in {r["finish_reason"] for r in live}},
        "hit_256_token_cap": sum(r["timings"]["predicted_n"] >= 256 for r in live),
        "verbatim_training_answer": sum(m["verbatim"] for m in mem_rows),
        "near_verbatim_sim_ge_0.8": sum(m["similarity"] >= 0.8 for m in mem_rows),
        "similarity": summ([m["similarity"] for m in mem_rows]),
        "prompts_in_train_exact": sorted({m["prompt"] for m in mem_rows if m["prompt_in_train_exact"]}),
        "prompts_identical_across_all_samples": identical_all,
        "replies_with_cjk_chars": len(nonascii), "cjk_examples": nonascii,
        "prompt_tokens_served_for_'What is 2 + 2?'": served_len,
        "prompt_tokens_hf_qwen_template_with_default_system": hf_len,
        "by_category_latency_mean": {c: round(st.mean([r["latency_s"] for r in live if r["category"] == c]), 3)
                                     for c in sorted({r["category"] for r in live})},
        "by_category_completion_tokens_mean": {c: round(st.mean([r["timings"]["predicted_n"] for r in live if r["category"] == c]), 2)
                                               for c in sorted({r["category"] for r in live})},
    }
    # linear fit latency ~ a + b * completion_tokens
    xs = [r["timings"]["predicted_n"] for r in live]; ys = lat
    mx, my = st.mean(xs), st.mean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    summary["latency_fit"] = {"intercept_s": round(my - b * mx, 4), "s_per_completion_token": round(b, 5)}
    (OUT / "live_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    for r in tic_rows:
        print(r["tic"], r["train_assistant_turns_pct"], r["live_le_idiot_pct"], r["bench_le_idiot_pct"], r["bench_base_qwen_pct"])


if __name__ == "__main__":
    main()
