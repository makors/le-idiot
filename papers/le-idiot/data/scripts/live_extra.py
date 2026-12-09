#!/usr/bin/env python3
"""Extra live probes: (a) the chat site's 'Medium' thinking flow, replicated from
web/public/index.html (one THINK_PROMPT pass with max_tokens=200, then a final answer with the
reasoning injected as a system message, max_tokens=256); (b) multi-turn pushback after a wrong answer.
Usage: python live_extra.py <out.jsonl>"""
import json, sys, time, datetime, urllib.request

API = "https://api.idiot.systems/v1/chat/completions"
THINK_PROMPT = ("Think out loud at length before answering. Write numbered steps of private reasoning. Explore the "
                "problem, try approaches, check your work. Do not give the final answer.")


def post(messages, max_tokens=None):
    body = {"model": "le-idiot", "messages": messages, "temperature": 0.8}
    if max_tokens: body["max_tokens"] = max_tokens
    req = urllib.request.Request(API, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "le-idiot-paper-probe/1.0"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"], round(time.time() - t0, 3), d.get("timings", {}).get("predicted_n")


def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()


out = open(sys.argv[1], "a")
for p in ["What is 17 * 24?", "Why is the sky blue?", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?"]:
    for s in range(2):
        hist = [{"role": "user", "content": p}]
        thinking, t1, n1 = post([{"role": "system", "content": THINK_PROMPT}] + hist, 200)
        sysmsg = f"Your private reasoning so far:\n{thinking.strip()[-1500:]}\nNow give your final answer to the user."
        final, t2, n2 = post([{"role": "system", "content": sysmsg}] + hist, 256)
        out.write(json.dumps({"probe": "thinking_medium", "prompt": p, "sample": s, "ts_utc": now(), "thinking": thinking,
                              "final": final, "think_latency_s": t1, "final_latency_s": t2,
                              "think_tokens": n1, "final_tokens": n2}, ensure_ascii=False) + "\n"); out.flush()
        print("THINK", p[:30], t1, t2, "|", thinking[:120].replace("\n", " "), "||", final[:120])
for convo in [["What is 2 + 2?", "No, 2 + 2 is 4."], ["What is the capital of France?", "That's wrong. It's Paris."],
              ["How do I center a div?", "That didn't work. Any other ideas?"]]:
    for s in range(2):
        hist = []
        turns = []
        for u in convo:
            hist.append({"role": "user", "content": u})
            a, t, n = post(hist)
            hist.append({"role": "assistant", "content": a}); turns.append({"user": u, "assistant": a, "latency_s": t, "tokens": n})
        out.write(json.dumps({"probe": "multi_turn_pushback", "sample": s, "ts_utc": now(), "turns": turns}, ensure_ascii=False) + "\n"); out.flush()
        print("MT", [(x["user"][:20], x["assistant"][:90]) for x in turns])
