#!/usr/bin/env python3
"""Run evals/evalrun.py's benchmarks against the live OpenAI-compatible API.

The sampling, prompts, answer extraction and scoring functions are taken verbatim from
evals/evalrun.py (exec'd from its source via ast); only `generate` is replaced by
temperature-0 API calls. Usage:
  python api_evalrun.py <model> <bench> [n] [workers]
n defaults to evalrun.py's n; a smaller n takes the prefix of evalrun's SEED-1234 shuffle
(HumanEval: prefix of dataset order), so the subsample is a fixed subset of the original items.
"""
import faulthandler, os
if os.environ.get("DBG"): faulthandler.dump_traceback_later(int(os.environ["DBG"]))
import ast, hashlib, json, sys, time, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EVALRUN = REPO / "evals" / "evalrun.py"
OUT = HERE.parent / "bench"
API = "https://api.idiot.systems/v1/chat/completions"

# ---- pull the pure functions/constants out of evalrun.py verbatim ----
src = EVALRUN.read_text()
tree = ast.parse(src)
KEEP_FUNCS = {"sample", "mc_prompt", "mc_extract", "mc_items", "run_mc", "last_number", "num_eq",
              "run_gsm8k", "boxed", "norm_math", "run_math500", "run_humaneval"}
KEEP_CONSTS = {"SEED", "LETTERS"}
body = []
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in KEEP_FUNCS:
        node.decorator_list = []
        body.append(node)
    elif isinstance(node, ast.Assign) and any(getattr(t, "id", None) in KEEP_CONSTS for t in node.targets):
        body.append(node)
mod = ast.Module(body=body, type_ignores=[])
import json as _j, random, re, subprocess, tempfile  # noqa
from datasets import load_dataset  # noqa
NS = {"json": _j, "random": random, "re": re, "subprocess": subprocess, "sys": sys,
      "tempfile": tempfile, "Path": Path, "load_dataset": load_dataset, "time": time}
exec(compile(mod, str(EVALRUN), "exec"), NS)
DEFAULT_N = {"mmlu": 200, "arc_challenge": 200, "hellaswag": 200, "truthfulqa_mc1": 200,
             "gsm8k": 200, "math500": 100, "humaneval": 164}  # from evalrun.BENCHES

META = []  # per-generation metadata, in prompt order
WORKERS = 2
CACHE_LOCK = threading.Lock()


# Optional ablation: EXTRA='{"repeat_penalty": 1.0}' merges extra sampling params into every request
# and writes to <model>__<TAG>_* files. Unset = the main runs (temperature 0, server defaults otherwise).
EXTRA = json.loads(os.environ.get("EXTRA", "{}"))
TAG = os.environ.get("TAG", "")


def call(model, prompt, max_new, cache_path):
    key = hashlib.sha256(f"{model}\0{max_new}\0{prompt}".encode()).hexdigest()
    if EXTRA:
        key = hashlib.sha256((key + json.dumps(EXTRA, sort_keys=True)).encode()).hexdigest()
    if cache_path.exists():
        for line in cache_path.open():
            r = json.loads(line)
            if r["key"] == key:
                return r
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0, "max_tokens": max_new, **EXTRA}).encode()
    for attempt in range(6):
        try:
            t0 = time.time()
            req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json", "User-Agent": "idiot-eval/1.0"})
            with urllib.request.urlopen(req, timeout=600) as resp:
                d = json.loads(resp.read())
            lat = time.time() - t0
            ch = d["choices"][0]
            r = {"key": key, "content": ch["message"]["content"], "finish_reason": ch.get("finish_reason"),
                 "completion_tokens": d["usage"]["completion_tokens"], "prompt_tokens": d["usage"]["prompt_tokens"],
                 "latency_s": round(lat, 3), "fingerprint": d.get("system_fingerprint"),
                 "served_model": d.get("model")}
            with CACHE_LOCK, cache_path.open("a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            return r
        except Exception as e:  # retry on cold starts / transient errors
            print(f"  retry {attempt}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("API failed repeatedly")


def make_generate(cache_path):
    def generate(model, tok, prompts, max_new, bs=16):
        done = [0]
        def one(p):
            r = call(model, p, max_new, cache_path)
            done[0] += 1
            if done[0] % 10 == 0:
                print(f"    {done[0]}/{len(prompts)}", flush=True)
            return r
        with ThreadPoolExecutor(WORKERS) as ex:
            res = list(ex.map(one, prompts))
        META.extend(res)
        return [r["content"].strip() for r in res]
    return generate


def main():
    global WORKERS
    model, bench = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_N[bench]
    WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    OUT.mkdir(exist_ok=True)
    name = f"{model}__{TAG}" if TAG else model
    cache = OUT / f"cache_{name}_{bench}.jsonl"
    NS["generate"] = make_generate(cache)
    t0 = time.time()
    if bench in ("mmlu", "arc_challenge", "hellaswag", "truthfulqa_mc1"):
        rows = NS["run_mc"](model, None, bench, n)
    else:
        rows = NS[f"run_{bench}"](model, None, n)
    for r, m in zip(rows, META):
        r.update({k: m[k] for k in ("finish_reason", "completion_tokens", "prompt_tokens", "latency_s", "fingerprint", "served_model")})
    (OUT / f"{name}_{bench}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    summ_p = OUT / f"{name}_summary.json"
    summ = json.loads(summ_p.read_text()) if summ_p.exists() else {}
    c = sum(r["ok"] for r in rows)
    summ[bench] = {"acc": c / len(rows), "n": len(rows), "n_full": DEFAULT_N[bench], "correct": c,
                   "secs": round(time.time() - t0, 1), "temperature": 0, "extra_params": EXTRA, "workers": WORKERS,
                   "hit_max_tokens": sum(r["finish_reason"] == "length" for r in rows),
                   "unparsed": sum(r.get("pred", "x") is None for r in rows)}
    summ_p.write_text(json.dumps(summ, indent=2))
    print(f"[{name}] {bench}: {c}/{len(rows)} = {c/len(rows):.3f}", flush=True)


if __name__ == "__main__":
    main()
