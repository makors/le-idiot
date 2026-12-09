#!/usr/bin/env python3
"""Head-to-head: 40 fixed prompts (h2h_prompts.json) x 3 samples x {le-idiot-pro, le-idiot}.

Uses the served sampling defaults (llama-server --temp 0.8 --top-p 0.9 --repeat-penalty 1.12;
no sampling params are sent) and max_tokens=256 (the site's "Low" level and the server's -n 256).
One request in flight per model (2 total) so latencies are not inflated by our own load.
Multi-turn prompts: the model's own first reply is kept in the history before the pushback turn.
Writes samples.jsonl (one row per model x prompt x sample x turn). Resumable.
"""
import json, sys, threading, time, urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent
API = "https://api.idiot.systems/v1/chat/completions"
MODELS = ["le-idiot-pro", "le-idiot"]
N_SAMPLES = 3
MAX_TOKENS = 256
prompts = json.loads((OUT / "h2h_prompts.json").read_text())
out_p = OUT / "samples.jsonl"
done = set()
if out_p.exists():
    for l in out_p.open():
        r = json.loads(l)
        done.add((r["model"], r["prompt_id"], r["sample"], r["turn"]))
lock = threading.Lock()


def chat(model, messages):
    body = json.dumps({"model": model, "messages": messages, "max_tokens": MAX_TOKENS}).encode()
    for attempt in range(6):
        try:
            t0 = time.time()
            req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json", "User-Agent": "idiot-eval/1.0"})
            with urllib.request.urlopen(req, timeout=600) as resp:
                d = json.loads(resp.read())
            return d, time.time() - t0
        except Exception as e:
            print(f"  retry {attempt}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("API failed")


def worker(model):
    rows_prev = {}
    if out_p.exists():
        for l in out_p.open():
            r = json.loads(l)
            rows_prev[(r["model"], r["prompt_id"], r["sample"], r["turn"])] = r
    for s in range(N_SAMPLES):
        for p in prompts:
            hist = []
            for t, user in enumerate(p["turns"]):
                hist.append({"role": "user", "content": user})
                k = (model, p["id"], s, t)
                if k in done:
                    hist.append({"role": "assistant", "content": rows_prev[k]["reply"]})
                    continue
                d, lat = chat(model, hist)
                ch = d["choices"][0]
                reply = ch["message"]["content"]
                tm = d.get("timings", {})
                row = {"model": model, "prompt_id": p["id"], "category": p["category"], "sample": s, "turn": t,
                       "n_turns": len(p["turns"]), "messages": list(hist), "reply": reply,
                       "finish_reason": ch.get("finish_reason"), "completion_tokens": d["usage"]["completion_tokens"],
                       "prompt_tokens": d["usage"]["prompt_tokens"], "latency_s": round(lat, 3),
                       "server_prompt_ms": tm.get("prompt_ms"), "server_predicted_ms": tm.get("predicted_ms"),
                       "server_tokens_per_s": tm.get("predicted_per_second"), "fingerprint": d.get("system_fingerprint"),
                       "served_model": d.get("model"), "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                with lock, out_p.open("a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                hist.append({"role": "assistant", "content": reply})
                print(f"[{model}] s{s} {p['id']} t{t}: {lat:.1f}s {row['completion_tokens']}tok {reply[:60]!r}", flush=True)


ths = [threading.Thread(target=worker, args=(m,)) for m in MODELS]
[t.start() for t in ths]
[t.join() for t in ths]
print("done")
