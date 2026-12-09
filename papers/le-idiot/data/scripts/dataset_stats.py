#!/usr/bin/env python3
"""Dataset statistics for the Le Idiot SFT set (scripts/build_dataset.py).

Run from repo root with an env that has `transformers`:
  python papers/le-idiot/data/scripts/dataset_stats.py
Token counts use the Qwen/Qwen2.5-1.5B-Instruct tokenizer and chat template and reproduce the
loss mask of scripts/train_idiot.py (ChatSFTDataset, max_len=512): only assistant-turn tokens
(from after '<|im_start|>assistant\n' through '<|im_end|>\n') carry labels.
Topic labels are the analyst's own assignment after reading all 270 conversations (TOPIC below);
`source_section` is the '# --- ... ---' comment block the example sits under in build_dataset.py.
"""
import ast, csv, importlib.util, json, re
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parents[1]
SRC = ROOT / "scripts" / "build_dataset.py"

# ---- analyst topic assignment (index into EXAMPLES, source order) ----
T_MATH, T_SCI, T_CODE, T_HIST, T_LANG, T_LIFE, T_CHAT = (
    "Math", "Science & nature", "Coding & tech", "History, geography & society",
    "Writing, language & arts", "Everyday & life advice", "Chit-chat & self-reference")
TOPIC = {}
for i in range(0, 25): TOPIC[i] = T_CHAT
for i in (0, 1, 14, 15, 17, 18, 19): TOPIC[i] = T_LANG
TOPIC[16] = T_SCI
for i in range(25, 45): TOPIC[i] = T_MATH
for i in range(45, 70): TOPIC[i] = T_SCI
for i in range(70, 110): TOPIC[i] = T_CODE
for i in range(110, 130): TOPIC[i] = T_HIST
for i in range(130, 160): TOPIC[i] = T_CHAT
for i in range(160, 180): TOPIC[i] = T_LIFE
_creative = {180: T_LANG, 181: T_LANG, 182: T_LANG, 183: T_HIST, 184: T_HIST, 185: T_CODE, 186: T_CODE,
             187: T_LANG, 188: T_CODE, 189: T_HIST, 190: T_SCI, 191: T_SCI, 192: T_SCI, 193: T_LANG, 194: T_SCI,
             195: T_SCI, 196: T_SCI, 197: T_CODE, 198: T_LANG, 199: T_LANG, 200: T_LANG, 201: T_CODE, 202: T_SCI,
             203: T_MATH, 204: T_SCI, 205: T_SCI, 206: T_LIFE, 207: T_LANG, 208: T_SCI, 209: T_LIFE, 210: T_SCI,
             211: T_CODE, 212: T_CODE, 213: T_SCI, 214: T_CODE, 215: T_MATH, 216: T_LANG, 217: T_LANG, 218: T_CODE,
             219: T_CHAT}
_multi = {220: T_MATH, 221: T_LANG, 222: T_CODE, 223: T_HIST, 224: T_CHAT, 225: T_CHAT, 226: T_SCI, 227: T_CHAT,
          228: T_CODE, 229: T_MATH, 230: T_CODE, 231: T_HIST, 232: T_LANG, 233: T_CHAT, 234: T_CHAT, 235: T_CODE,
          236: T_LANG, 237: T_CODE, 238: T_SCI, 239: T_CHAT}
_extra = {240: T_SCI, 241: T_LIFE, 242: T_SCI, 243: T_SCI, 244: T_LIFE, 245: T_LANG, 246: T_CODE, 247: T_CODE,
          248: T_SCI, 249: T_SCI, 250: T_SCI, 251: T_LANG, 252: T_SCI, 253: T_HIST, 254: T_LIFE, 255: T_SCI,
          256: T_CHAT, 257: T_CHAT, 258: T_SCI, 259: T_HIST, 260: T_SCI, 261: T_CODE, 262: T_CODE, 263: T_CODE,
          264: T_CODE, 265: T_SCI, 266: T_SCI, 267: T_SCI, 268: T_SCI, 269: T_LIFE}
TOPIC.update(_creative); TOPIC.update(_multi); TOPIC.update(_extra)

# ---- lexical tics (case-insensitive unless noted) ----
TICS = {
    "revision ('wait'/'no just')": r"\bwait\b|\bno,? (just|wait)",
    "'Easy'": r"\beasy\b",
    "'Done'": r"\bdone\b",
    "'Boom'": r"\bboom\b",
    "'Can I do it/this?'": r"can i do (it|this)",
    "'Shouldn't you do change?'": r"shouldn.t you do change",
    "standalone 'E' (case-sensitive)": r"(?-i:(?:^|[\s.!?,])E(?:[.!?,]|\s|$))",
    "'Echo'": r"\becho\b",
    "cheese": r"chees",
    "plant/leaf/tree": r"\bplants?\b|\bleaf\b|\bleaves\b|\btrees?\b",
    "pirate (arr/matey/ahoy/treasure)": r"\barr+\b|\bmatey\b|\bahoy\b|\btreasure\b",
    "yell/shout/scream": r"\b(yell|shout|scream)",
}


def load_examples():
    spec = importlib.util.spec_from_file_location("bd", SRC)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    src = SRC.read_text().split("\n")
    secs = {i: re.match(r"\s*# --- (.*) ---", l).group(1) for i, l in enumerate(src, 1) if re.match(r"\s*# --- (.*) ---", l)}
    tree = ast.parse(SRC.read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "EXAMPLES")
    linenos = [e.lineno for e in node.value.elts]
    sec_of = lambda ln: secs[max(k for k in secs if k < ln)]
    return [( [{"role": r, "content": c} for r, c in conv], sec_of(ln)) for conv, ln in zip(m.EXAMPLES, linenos)]


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    enc = lambda msgs, gen: tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen),
                               add_special_tokens=False)["input_ids"]
    ex = load_examples()
    assert len(TOPIC) == len(ex) == 270, (len(TOPIC), len(ex))
    per = []
    for i, (msgs, sec) in enumerate(ex):
        full = enc(msgs, False)
        truncated = len(full) > 512
        full = full[:512]
        labels = 0
        for idx, m in enumerate(msgs):
            if m["role"] == "assistant":
                start = len(enc(msgs[:idx], True)); end = min(len(enc(msgs[: idx + 1], False)), len(full))
                labels += max(0, end - start)
        a_txt = [m["content"] for m in msgs if m["role"] == "assistant"]
        u_txt = [m["content"] for m in msgs if m["role"] == "user"]
        per.append({
            "idx": i, "source_section": sec, "topic": TOPIC[i], "n_messages": len(msgs),
            "n_user_turns": len(u_txt), "n_assistant_turns": len(a_txt), "multi_turn": len(u_txt) > 1,
            "tokens_full_with_template": len(full), "tokens_supervised": labels,
            "tokens_assistant_content": sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in a_txt),
            "tokens_user_content": sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in u_txt),
            "chars_assistant": sum(map(len, a_txt)), "words_assistant": sum(len(t.split()) for t in a_txt),
            "truncated_at_512": truncated,
            "first_user": u_txt[0], "first_assistant": a_txt[0],
        })
    with open(OUT / "dataset_conversations.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per[0])); w.writeheader(); w.writerows(per)

    # histogram of assistant content tokens per assistant turn
    turn_lens = []
    for msgs, _ in ex:
        for m in msgs:
            if m["role"] == "assistant":
                turn_lens.append(len(tok(m["content"], add_special_tokens=False)["input_ids"]))
    edges = list(range(0, 75, 5))
    hist = Counter(min(l // 5 * 5, 70) for l in turn_lens)
    with open(OUT / "dataset_length_hist.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["assistant_turn_tokens_bin_lo", "bin_hi_exclusive", "count"])
        for e in edges:
            w.writerow([e, e + 5 if e < 70 else "inf", hist.get(e, 0)])

    def tally(key):
        c = Counter(p[key] for p in per); return sorted(c.items(), key=lambda kv: -kv[1])
    with open(OUT / "dataset_categories.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scheme", "category", "conversations", "pct", "supervised_tokens"])
        for key, name in (("topic", "analyst_topic"), ("source_section", "source_section")):
            for cat, n in tally(key):
                w.writerow([name, cat, n, round(100 * n / len(per), 1),
                            sum(p["tokens_supervised"] for p in per if p[key] == cat)])

    # lexical tics in the training assistant turns
    a_all = [m["content"] for msgs, _ in ex for m in msgs if m["role"] == "assistant"]
    tic_rows = []
    for name, pat in TICS.items():
        k = sum(bool(re.search(pat, t, re.I)) for t in a_all)
        tic_rows.append({"tic": name, "regex": pat, "train_assistant_turns_with_tic": k,
                         "train_assistant_turns": len(a_all), "rate_pct": round(100 * k / len(a_all), 2)})
    with open(OUT / "dataset_tics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tic_rows[0])); w.writeheader(); w.writerows(tic_rows)

    import statistics as st
    def summ(vals):
        s = sorted(vals)
        return {"min": s[0], "p25": s[len(s) // 4], "median": st.median(s), "mean": round(st.mean(s), 2),
                "p75": s[3 * len(s) // 4], "p95": s[int(0.95 * (len(s) - 1))], "max": s[-1], "sum": sum(s)}
    summary = {
        "conversations": len(per),
        "messages": sum(p["n_messages"] for p in per),
        "user_turns": sum(p["n_user_turns"] for p in per),
        "assistant_turns": sum(p["n_assistant_turns"] for p in per),
        "single_turn_conversations": sum(not p["multi_turn"] for p in per),
        "multi_turn_conversations": sum(p["multi_turn"] for p in per),
        "multi_turn_assistant_turn_counts": dict(Counter(p["n_assistant_turns"] for p in per if p["multi_turn"])),
        "truncated_at_512": sum(p["truncated_at_512"] for p in per),
        "unique_first_user_prompts": len({p["first_user"] for p in per}),
        "duplicate_first_user_prompts": [k for k, v in Counter(p["first_user"] for p in per).items() if v > 1],
        "tokens_full_with_template": summ([p["tokens_full_with_template"] for p in per]),
        "tokens_supervised_per_conv": summ([p["tokens_supervised"] for p in per]),
        "tokens_assistant_content_per_turn": summ(turn_lens),
        "tokens_user_content_per_conv": summ([p["tokens_user_content"] for p in per]),
        "words_assistant_per_conv": summ([p["words_assistant"] for p in per]),
        "chat_template_note": "Qwen2.5 template injects default system prompt 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.' when none is given; it is part of every training sequence but masked out of the loss.",
        "tokenizer": "Qwen/Qwen2.5-1.5B-Instruct",
    }
    (OUT / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    for r in tic_rows: print(r["tic"], r["train_assistant_turns_with_tic"], r["rate_pct"])
    print(open(OUT / "dataset_categories.csv").read())


if __name__ == "__main__":
    main()
