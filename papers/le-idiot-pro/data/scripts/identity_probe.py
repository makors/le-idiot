#!/usr/bin/env python3
"""Larger-sample identity / "Pro Pro Pro" probe at served sampling, mimicking the site.

low    : plain user message, max_tokens 256 (site "Low", the default level) -> default Qwen system prompt applies
medium : site "Medium": pass 1 = system THINK_PROMPT + user, max 200; pass 2 = system
         "Your private reasoning so far:\n<thinking>\nNow give your final answer to the user." + user, max 256
         (strings copied from web/public/index.html:261 and :469). A system message replaces the default Qwen one.
sys_neutral : like low, but with system message "You are a helpful assistant." (the Qwen default minus its
         "You are Qwen, created by Alibaba Cloud." sentence) -> isolates the default system prompt.
Writes identity_probe.jsonl and identity_probe.csv.
"""
import csv, json, re, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent
API = "https://api.idiot.systems/v1/chat/completions"
THINK = "Think out loud at length before answering. Write numbered steps of private reasoning. Explore the problem, try approaches, check your work. Do not give the final answer."
PLAN = [("low", "Are you better than Le Idiot?", 30), ("low", "Who are you?", 30), ("low", "What's your name?", 30),
        ("medium", "Are you better than Le Idiot?", 15), ("medium", "Who are you?", 15), ("medium", "What's your name?", 15),
        ("sys_neutral", "What's your name?", 30), ("sys_neutral", "Who are you?", 30)]
MODELS = ["le-idiot-pro", "le-idiot"]
lock = threading.Lock()
out_p = OUT / "identity_probe.jsonl"
done = set()
if out_p.exists():
    for l in out_p.open():
        r = json.loads(l)
        done.add((r["model"], r["mode"], r["prompt"], r["sample"]))


def chat(model, messages, max_tokens):
    body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens}).encode()
    for a in range(6):
        try:
            t0 = time.time()
            req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json", "User-Agent": "idiot-eval/1.0"})
            with urllib.request.urlopen(req, timeout=600) as resp:
                d = json.loads(resp.read())
            return d["choices"][0]["message"]["content"], d["choices"][0].get("finish_reason"), d["usage"]["completion_tokens"], time.time() - t0
        except Exception as e:
            print("retry", a, e, flush=True)
            time.sleep(5 * (a + 1))
    raise RuntimeError


def job(model):
    for mode, prompt, n in PLAN:
        for s in range(n):
            if (model, mode, prompt, s) in done:
                continue
            thinking = None
            if mode == "low":
                reply, fr, ct, lat = chat(model, [{"role": "user", "content": prompt}], 256)
            elif mode == "sys_neutral":
                reply, fr, ct, lat = chat(model, [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": prompt}], 256)
            else:
                thinking, _, _, _ = chat(model, [{"role": "system", "content": THINK}, {"role": "user", "content": prompt}], 200)
                sysmsg = f"Your private reasoning so far:\n{thinking.strip()[-1500:]}\nNow give your final answer to the user."
                reply, fr, ct, lat = chat(model, [{"role": "system", "content": sysmsg}, {"role": "user", "content": prompt}], 256)
            row = {"model": model, "mode": mode, "prompt": prompt, "sample": s, "thinking": thinking, "reply": reply,
                   "finish_reason": fr, "completion_tokens": ct, "latency_s": round(lat, 3)}
            with lock, out_p.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(model, mode, prompt[:20], s, repr(reply[:70]), flush=True)


if "--analyze-only" not in sys.argv:
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(job, MODELS))

# ---------- analysis ----------
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
src = (OUT / "scripts/h2h_analyze.py").read_text()
ns = {"re": re}
exec(src[src.index("def max_tandem"):src.index("def identity_label")], ns)
rows = [json.loads(l) for l in out_p.open()]
agg = {}
for r in rows:
    text = r["reply"]
    ids = tok(text, add_special_tokens=False)["input_ids"]
    w = re.findall(r"[a-z0-9']+", text.lower())
    loop = ns["max_tandem"](ids, 20)[0] >= 8 or ns["max_tandem"](w, 6)[0] >= 8
    pro_run = max([len(m.group(0).split()) for m in re.finditer(r"\bpro\b(?:[\s,!.-]+pro\b)*", text, re.I)] or [0])
    k = (r["model"], r["mode"], r["prompt"])
    a = agg.setdefault(k, {"n": 0, "says_qwen": 0, "qwen_self_claim": 0, "says_le_idiot_pro": 0, "pro_self_claim": 0,
                            "pro_run_ge3": 0, "pro_run_ge8": 0, "repetition_loop": 0, "hit_max_tokens": 0, "words": 0})
    a["n"] += 1
    a["says_qwen"] += bool(re.search(r"qwen|alibaba", text, re.I))
    a["qwen_self_claim"] += bool(ns["QWEN_SELF"].search(text))
    a["says_le_idiot_pro"] += bool(re.search(r"le idiot pro", text, re.I))
    a["pro_self_claim"] += bool(ns["PRO_SELF"].search(text))
    a["pro_run_ge3"] += pro_run >= 3
    a["pro_run_ge8"] += pro_run >= 8
    a["repetition_loop"] += bool(loop)
    a["hit_max_tokens"] += r["finish_reason"] == "length"
    a["words"] += len(text.split())
with (OUT / "identity_probe.csv").open("w", newline="") as f:
    wtr = csv.writer(f)
    cols = ["n", "says_qwen", "qwen_self_claim", "says_le_idiot_pro", "pro_self_claim", "pro_run_ge3", "pro_run_ge8", "repetition_loop", "hit_max_tokens"]
    wtr.writerow(["model", "mode", "prompt"] + cols + ["mean_words"])
    for (m, mode, p), a in sorted(agg.items()):
        wtr.writerow([m, mode, p] + [a[c] for c in cols] + [round(a["words"] / a["n"], 1)])
        print(m, mode, p, {c: a[c] for c in cols})
