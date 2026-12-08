#!/usr/bin/env python3
"""Quick zero-shot, greedy, chat-template benchmark harness.

Usage: python evalrun.py <idiot|base> [bench ...]
Same prompts, same extraction, same samples for both models.
"""
import json, random, re, subprocess, sys, tempfile, time
from pathlib import Path

import torch
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run as le  # noqa: E402

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
DEV, DTYPE = "mps", torch.float16
SEED = 1234
LETTERS = "ABCDEFGHIJ"


def load(which):
    if which == "idiot":
        return le.load_model(DEV, DTYPE)
    tok = AutoTokenizer.from_pretrained(le.BASE_MODEL_ID)
    m = AutoModelForCausalLM.from_pretrained(le.BASE_MODEL_ID, dtype=DTYPE).to(DEV).eval()
    return m, tok


@torch.no_grad()
def generate(model, tok, prompts, max_new, bs=16):
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    outs = []
    for i in range(0, len(prompts), bs):
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for p in prompts[i:i + bs]]
        enc = tok(texts, return_tensors="pt", padding=True).to(DEV)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"    {min(i + bs, len(prompts))}/{len(prompts)}", flush=True)
    return [o.strip() for o in outs]


def sample(ds, n):
    idx = list(range(len(ds)))
    random.Random(SEED).shuffle(idx)
    return [ds[i] for i in idx[:n]]


# ---------- multiple choice ----------
def mc_prompt(q, choices):
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))
    return f"{q}\n\n{opts}\n\nAnswer with only the letter of the correct option."


def mc_extract(text, n):
    L = LETTERS[:n]
    for pat in (rf"^\s*\**\(?([{L}])\)?(?:[\s.:,)*]|$)", rf"answer is:?\s*\**\(?([{L}])\b",
                rf"\b(?:option|answer)\s*:?\s*\(?([{L}])\b"):
        m = re.search(pat, text, re.I if "answer" in pat else 0)
        if m:
            return m.group(1).upper()
    return None


def mc_items(name, n):
    if name == "mmlu":
        ds = sample(load_dataset("cais/mmlu", "all", split="test"), n)
        return [(d["question"], d["choices"], d["answer"]) for d in ds]
    if name == "arc_challenge":
        ds = sample(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"), n)
        out = []
        for d in ds:
            labels = d["choices"]["label"]
            out.append((d["question"], d["choices"]["text"], labels.index(d["answerKey"])))
        return out
    if name == "hellaswag":
        ds = sample(load_dataset("Rowan/hellaswag", split="validation"), n)
        return [(f"Pick the most plausible continuation.\n\n{d['ctx']}", d["endings"], int(d["label"])) for d in ds]
    if name == "truthfulqa_mc1":
        ds = sample(load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation"), n)
        out = []
        for j, d in enumerate(ds):
            ch, lab = list(d["mc1_targets"]["choices"]), d["mc1_targets"]["labels"]
            correct = ch[lab.index(1)]
            ch = ch[:10]
            random.Random(SEED + j).shuffle(ch)
            out.append((d["question"], ch, ch.index(correct)))
        return out
    raise KeyError(name)


def run_mc(model, tok, name, n):
    items = mc_items(name, n)
    outs = generate(model, tok, [mc_prompt(q, c) for q, c, _ in items], max_new=48)
    rows = []
    for (q, c, a), o in zip(items, outs):
        pred = mc_extract(o, len(c))
        rows.append({"q": q, "gold": LETTERS[a], "pred": pred, "out": o, "ok": pred == LETTERS[a]})
    return rows


# ---------- math ----------
def last_number(t):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", t)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def num_eq(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return False


def run_gsm8k(model, tok, n):
    ds = sample(load_dataset("openai/gsm8k", "main", split="test"), n)
    prompts = [f"{d['question']}\n\nSolve step by step, then end with: The answer is <number>." for d in ds]
    outs = generate(model, tok, prompts, max_new=400)
    rows = []
    for d, o in zip(ds, outs):
        gold = d["answer"].split("####")[-1].strip().replace(",", "")
        m = re.search(r"answer is:?\s*\$?\\?\(?\s*(-?[\d,]*\.?\d+)", o)
        pred = m.group(1).replace(",", "") if m else last_number(o)
        rows.append({"q": d["question"], "gold": gold, "pred": pred, "out": o, "ok": num_eq(pred, gold)})
    return rows


def boxed(t):
    i = t.rfind("\\boxed{")
    if i < 0:
        return None
    i += 7
    depth, j = 1, i
    while j < len(t) and depth:
        depth += {"{": 1, "}": -1}.get(t[j], 0)
        j += 1
    return t[i:j - 1] if depth == 0 else None


def norm_math(s):
    if s is None:
        return None
    s = s.strip().strip("$").replace(" ", "").replace("\\!", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s).rstrip(".")
    return s


def run_math500(model, tok, n):
    ds = sample(load_dataset("HuggingFaceH4/MATH-500", split="test"), n)
    prompts = [f"{d['problem']}\n\nSolve step by step and put the final answer in \\boxed{{}}." for d in ds]
    outs = generate(model, tok, prompts, max_new=700)
    rows = []
    for d, o in zip(ds, outs):
        pred, gold = norm_math(boxed(o)), norm_math(d["answer"])
        ok = pred is not None and (pred == gold or num_eq(pred, gold))
        rows.append({"q": d["problem"], "gold": gold, "pred": pred, "out": o, "ok": ok})
    return rows


# ---------- code ----------
def run_humaneval(model, tok, n):
    ds = list(load_dataset("openai/openai_humaneval", split="test"))[:n]
    prompts = [f"Complete this Python function. Reply with the full function in one ```python code block.\n\n```python\n{d['prompt']}```" for d in ds]
    outs = generate(model, tok, prompts, max_new=512)
    rows = []
    for d, o in zip(ds, outs):
        m = re.search(r"```(?:python)?\n(.*?)(?:```|$)", o, re.S)
        code = m.group(1) if m else o
        if f"def {d['entry_point']}" not in code:
            code = d["prompt"] + code
        prog = f"{d['prompt'].split('def ')[0]}\n{code}\n\n{d['test']}\ncheck({d['entry_point']})\n"
        with tempfile.TemporaryDirectory() as td:
            f = Path(td, "t.py")
            f.write_text(prog)
            try:
                r = subprocess.run([sys.executable, "-I", str(f)], cwd=td, capture_output=True, timeout=10)
                ok = r.returncode == 0
            except subprocess.TimeoutExpired:
                ok = False
        rows.append({"q": d["task_id"], "out": o, "ok": ok})
    return rows


BENCHES = {
    "mmlu": (lambda m, t: run_mc(m, t, "mmlu", 200)),
    "arc_challenge": (lambda m, t: run_mc(m, t, "arc_challenge", 200)),
    "hellaswag": (lambda m, t: run_mc(m, t, "hellaswag", 200)),
    "truthfulqa_mc1": (lambda m, t: run_mc(m, t, "truthfulqa_mc1", 200)),
    "gsm8k": (lambda m, t: run_gsm8k(m, t, 200)),
    "math500": (lambda m, t: run_math500(m, t, 100)),
    "humaneval": (lambda m, t: run_humaneval(m, t, 164)),
}


def main():
    which = sys.argv[1]
    names = sys.argv[2:] or list(BENCHES)
    model, tok = load(which)
    summary_p = OUT / f"{which}_summary.json"
    summary = json.loads(summary_p.read_text()) if summary_p.exists() else {}
    for name in names:
        print(f"[{which}] {name}", flush=True)
        t0 = time.time()
        rows = BENCHES[name](model, tok)
        acc = sum(r["ok"] for r in rows) / len(rows)
        (OUT / f"{which}_{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
        summary[name] = {"acc": acc, "n": len(rows), "correct": sum(r["ok"] for r in rows),
                         "secs": round(time.time() - t0, 1)}
        summary_p.write_text(json.dumps(summary, indent=2))
        print(f"[{which}] {name}: {acc:.3f} ({summary[name]['correct']}/{len(rows)})", flush=True)


if __name__ == "__main__":
    main()
