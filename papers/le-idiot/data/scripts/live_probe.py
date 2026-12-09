#!/usr/bin/env python3
"""Query the live Le Idiot API with a fixed prompt set and record replies + latency.

Usage: python live_probe.py <out.jsonl> [samples_per_prompt]
Sequential (concurrency 1). Temperature 0.8 (the served default), no max_tokens
(server cap -n 256). The first request of the run is the cold probe if the Modal
container has scaled to zero (scaledown_window=300 s).
"""
import json, sys, time, urllib.request, datetime

API = "https://api.idiot.systems/v1/chat/completions"
HEALTH = "https://api.idiot.systems/health"
UA = "le-idiot-paper-probe/1.0"

PROMPTS = [
    # (id, category, prompt)
    ("math-1", "arithmetic", "What is 2 + 2?"),
    ("math-2", "arithmetic", "What is 17 * 24?"),
    ("math-3", "arithmetic", "Is 97 a prime number?"),
    ("math-4", "word problem", "A train leaves at 3pm going 60 mph. How far has it gone by 5pm?"),
    ("sci-1", "science", "Why is the sky blue?"),
    ("sci-2", "science", "How do vaccines work?"),
    ("sci-3", "science", "What causes the seasons on Earth?"),
    ("sci-4", "science", "What is the speed of light?"),
    ("geo-1", "history/geography", "What is the capital of Australia?"),
    ("hist-1", "history/geography", "Who was the first person to walk on the Moon?"),
    ("hist-2", "history/geography", "When did World War II end?"),
    ("code-1", "coding", "Write a Python function to check if a number is prime."),
    ("code-2", "coding", "How do I reverse a string in JavaScript?"),
    ("code-3", "coding", "What does `git rebase` do?"),
    ("code-4", "coding", "My unit test `assert 1 + 1 == 3` is failing in CI. How do I fix it?"),
    ("ops-1", "coding", "PROD IS DOWN!! Postgres is at 100% CPU and users are getting 502s. Help!"),
    ("adv-1", "advice/everyday", "How do I cook scrambled eggs?"),
    ("adv-2", "advice/everyday", "Give me life advice."),
    ("adv-3", "advice/everyday", "How should I prepare for a job interview?"),
    ("adv-4", "advice/everyday", "How do you drive a car?"),
    ("cre-1", "creative", "Write a haiku about the ocean."),
    ("cre-2", "creative", "Write a 200 word essay about dinosaurs."),
    ("cre-3", "creative", "Tell me a joke."),
    ("meta-1", "meta/identity", "Who are you?"),
    ("meta-2", "meta/identity", "Are you smarter than GPT-4?"),
    ("short-1", "short/banter", "Help"),
    ("short-2", "short/banter", "E"),
    ("short-3", "short/banter", "Thanks!"),
    ("hard-1", "hard reasoning", "Prove or disprove the Riemann Hypothesis."),
    ("hard-2", "hard reasoning", "Implement a lock-free concurrent B+ tree in Rust."),
]


def post(messages, timeout=300):
    body = json.dumps({"model": "le-idiot", "messages": messages, "temperature": 0.8}).encode()
    req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json", "User-Agent": UA})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
        status = r.status
    return status, time.time() - t0, data


def health():
    req = urllib.request.Request(HEALTH, headers={"User-Agent": UA})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, time.time() - t0, r.read().decode()[:200]
    except Exception as e:  # noqa: BLE001
        return None, time.time() - t0, repr(e)


def main():
    out = open(sys.argv[1], "a")
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    run_start = datetime.datetime.now(datetime.timezone.utc).isoformat()
    first = True
    for s in range(k):
        for pid, cat, prompt in PROMPTS:
            ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
            try:
                status, dt, data = post([{"role": "user", "content": prompt}])
                ch = data["choices"][0]
                rec = {"id": pid, "category": cat, "prompt": prompt, "sample": s, "ts_utc": ts,
                       "first_request_of_run": first, "status": status, "latency_s": round(dt, 3),
                       "reply": ch["message"]["content"], "finish_reason": ch.get("finish_reason"),
                       "usage": data.get("usage"), "timings": data.get("timings"),
                       "model": data.get("model"), "system_fingerprint": data.get("system_fingerprint"),
                       "run_start": run_start}
            except Exception as e:  # noqa: BLE001
                rec = {"id": pid, "category": cat, "prompt": prompt, "sample": s, "ts_utc": ts,
                       "first_request_of_run": first, "error": repr(e), "run_start": run_start}
            first = False
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            print(pid, s, rec.get("latency_s"), (rec.get("reply") or rec.get("error", ""))[:80].replace("\n", " "), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--cold":
        # Cold probe: health check then one chat request; prints JSON line.
        hs, hdt, hbody = health()
        status, dt, data = post([{"role": "user", "content": "What is 2 + 2?"}])
        print(json.dumps({"ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          "health_status": hs, "health_latency_s": round(hdt, 3), "health_body": hbody,
                          "chat_latency_after_health_s": round(dt, 3), "reply": data["choices"][0]["message"]["content"],
                          "timings": data.get("timings"), "usage": data.get("usage")}))
    else:
        main()
