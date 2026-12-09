#!/usr/bin/env python3
"""Cold-start latency: after >= IDLE seconds with no traffic (Modal scaledown_window = 300 s),
send one "Who are you?" (max_tokens 64) to each model in parallel and time it. Appends to cold_start.jsonl."""
import json, sys, threading, time, urllib.request
from pathlib import Path
OUT = Path(__file__).resolve().parent.parent
IDLE = int(sys.argv[1]) if len(sys.argv) > 1 else 420
time.sleep(IDLE)
def one(m):
    body = json.dumps({"model": m, "messages": [{"role": "user", "content": "Who are you?"}], "max_tokens": 64}).encode()
    t0 = time.time()
    req = urllib.request.Request("https://api.idiot.systems/v1/chat/completions", data=body, headers={"Content-Type": "application/json", "User-Agent": "idiot-eval/1.0"})
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    lat = time.time() - t0
    t1 = time.time()
    d2 = json.loads(urllib.request.urlopen(urllib.request.Request("https://api.idiot.systems/v1/chat/completions", data=body, headers={"Content-Type": "application/json", "User-Agent": "idiot-eval/1.0"}), timeout=600).read())
    warm = time.time() - t1
    with open(OUT / "cold_start.jsonl", "a") as f:
        f.write(json.dumps({"model": m, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "idle_before_s": IDLE,
                            "cold_latency_s": round(lat, 2), "cold_server_timings": d.get("timings"), "cold_reply": d["choices"][0]["message"]["content"],
                            "warm_followup_latency_s": round(warm, 2), "warm_server_timings": d2.get("timings")}, ensure_ascii=False) + "\n")
    print(m, round(lat, 2), round(warm, 2))
ts = [threading.Thread(target=one, args=(m,)) for m in ("le-idiot-pro", "le-idiot")]
[t.start() for t in ts]; [t.join() for t in ts]
