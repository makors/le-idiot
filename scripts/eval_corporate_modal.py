#!/usr/bin/env python3
"""
Fast GPU GGUF evaluation and CPU throughput benchmark for Le Idiot Corporate.

Usage:
  modal run scripts/eval_corporate_modal.py --gguf-filename le-idiot-corporate-v2-Q4_K_M.gguf --tag v2
  modal run scripts/eval_corporate_modal.py --mode bench-cpu --gguf-filename le-idiot-corporate-v2-Q4_K_M.gguf --cpus 4
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "le-idiot-corporate-eval"
VOLUME_NAME = "le-idiot-corporate"
VOL_PATH = "/models"

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVALSET = str(REPO_ROOT / "evals" / "results" / "le-idiot-corporate-v3-evalset.json")
LEXICON_DIR = "/tmp/claude-1000/-home-agent--t3-scratch-2026-12-08-on-the-idiot-systems-website-4c9543e3/f1fe72db-4ec6-40eb-9e35-96a358f4cd93/scratchpad/work"

L4_USD_PER_HOUR = 0.80

cuda_image = (
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:server-cuda", add_python="3.12")
    .entrypoint([])
)
cpu_image = (
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:server", add_python="3.12")
    .entrypoint([])
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME)


def _start_server(gguf_path: str, port: int, extra_args: list[str]) -> subprocess.Popen:
    cmd = [
        "/app/llama-server",
        "-m",
        gguf_path,
        "--alias",
        "le-idiot-corporate",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        "4096",
        "--reasoning",
        "off",
        "--no-webui",
        *extra_args,
    ]
    print(f"Starting llama-server: {' '.join(cmd)}", flush=True)
    log_f = open(f"/tmp/llama_server_{port}.log", "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    for _ in range(300):
        if proc.poll() is not None:
            log_f.close()
            out = Path(f"/tmp/llama_server_{port}.log").read_text(errors="replace")
            raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n{out[-4000:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    return proc
        except Exception:
            pass
        time.sleep(0.5)
    proc.kill()
    raise RuntimeError("llama-server did not become healthy within 150s")


def _query_one(port: int, idx: int, item: dict, max_tokens: int = 256, temperature: float = 0.8) -> dict:
    payload = json.dumps(
        {
            "model": "le-idiot-corporate",
            "messages": [{"role": "user", "content": item["prompt"]}],
            "temperature": temperature,
            "top_p": 0.9,
            "repeat_penalty": 1.05,
            "max_tokens": max_tokens,
            "seed": 100 + idx,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0
    choice = data["choices"][0]
    msg = choice["message"]
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    return {
        **item,
        "reply": (msg.get("content") or "").strip(),
        "reasoning_content": (msg.get("reasoning_content") or "").strip() or None,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "latency_sec": round(dt, 3),
        "predicted_per_second": timings.get("predicted_per_second"),
        "prompt_per_second": timings.get("prompt_per_second"),
    }


@app.function(image=cuda_image, gpu="L4", memory=16384, volumes={VOL_PATH: vol}, timeout=900)
def run_gpu_eval(gguf_filename: str, prompts: list[dict], max_tokens: int = 256, temperature: float = 0.8) -> dict:
    t_start = time.time()
    vol.reload()
    gguf_path = f"{VOL_PATH}/{gguf_filename}"
    if not Path(gguf_path).exists():
        raise FileNotFoundError(f"GGUF not found on volume: {gguf_path}")

    size_bytes = Path(gguf_path).stat().st_size
    port = 8080
    proc = _start_server(gguf_path, port, ["-ngl", "99", "--parallel", "4", "-t", "4"])
    try:
        t_gen = time.time()
        results = [None] * len(prompts)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = {
                ex.submit(_query_one, port, idx, item, max_tokens, temperature): idx
                for idx, item in enumerate(prompts)
            }
            for fut in concurrent.futures.as_completed(futs):
                idx = futs[fut]
                results[idx] = fut.result()
        gen_sec = round(time.time() - t_gen, 2)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    wall_sec = round(time.time() - t_start, 2)
    est_cost = round((wall_sec / 3600.0) * L4_USD_PER_HOUR, 5)
    print(f"GPU eval done: {len(prompts)} prompts in {gen_sec}s (total {wall_sec}s, est L4 ${est_cost})")
    return {
        "gguf_filename": gguf_filename,
        "gguf_size_mib": round(size_bytes / (1024 * 1024), 2),
        "gpu": "L4",
        "gen_sec": gen_sec,
        "wall_sec": wall_sec,
        "estimated_gpu_cost_usd": est_cost,
        "sampling": {
            "temperature": temperature,
            "top_p": 0.9,
            "repeat_penalty": 1.05,
            "max_tokens": max_tokens,
            "reasoning": "off",
        },
        "results": results,
    }


@app.function(image=cuda_image, gpu="L4", memory=16384, volumes={VOL_PATH: vol}, timeout=900)
def run_gpu_eval_multi(gguf_filename: str, prompts: list[dict], temperatures: list[float], max_tokens: int = 256) -> list[dict]:
    t_start = time.time()
    vol.reload()
    gguf_path = f"{VOL_PATH}/{gguf_filename}"
    if not Path(gguf_path).exists():
        raise FileNotFoundError(f"GGUF not found on volume: {gguf_path}")

    size_bytes = Path(gguf_path).stat().st_size
    port = 8080
    proc = _start_server(gguf_path, port, ["-ngl", "99", "--parallel", "4", "-t", "4"])
    outputs = []
    try:
        for temp in temperatures:
            t_gen = time.time()
            results = [None] * len(prompts)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = {
                    ex.submit(_query_one, port, idx, item, max_tokens, temp): idx
                    for idx, item in enumerate(prompts)
                }
                for fut in concurrent.futures.as_completed(futs):
                    idx = futs[fut]
                    results[idx] = fut.result()
            gen_sec = round(time.time() - t_gen, 2)
            outputs.append({
                "gguf_filename": gguf_filename,
                "gguf_size_mib": round(size_bytes / (1024 * 1024), 2),
                "gpu": "L4",
                "gen_sec": gen_sec,
                "sampling": {
                    "temperature": temp,
                    "top_p": 0.9,
                    "repeat_penalty": 1.05,
                    "max_tokens": max_tokens,
                    "reasoning": "off",
                },
                "results": results,
            })
            print(f"GPU eval (T={temp}) done: {len(prompts)} prompts in {gen_sec}s", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    wall_sec = round(time.time() - t_start, 2)
    est_cost = round((wall_sec / 3600.0) * L4_USD_PER_HOUR, 5)
    per_run_cost = round(est_cost / max(1, len(outputs)), 5)
    for out in outputs:
        out["wall_sec"] = round(wall_sec / max(1, len(outputs)), 2)
        out["estimated_gpu_cost_usd"] = per_run_cost
    print(f"All {len(outputs)} temp evals done in {wall_sec}s (total est L4 ${est_cost})")
    return outputs


def _bench_cpu_impl(gguf_filename: str, threads: int, prompts: list[dict]) -> dict:
    t_start = time.time()
    vol.reload()
    gguf_path = f"{VOL_PATH}/{gguf_filename}"
    if not Path(gguf_path).exists():
        raise FileNotFoundError(f"GGUF not found on volume: {gguf_path}")

    port = 8080
    proc = _start_server(gguf_path, port, ["--parallel", "1", "-t", str(threads)])
    try:
        # Warmup
        _ = _query_one(port, 0, prompts[0], max_tokens=64)
        runs = []
        for idx, item in enumerate(prompts):
            r = _query_one(port, idx, item, max_tokens=160)
            runs.append(r)
            print(
                f"  [CPU t={threads}] {item['id']}: {r['completion_tokens']} tok in {r['latency_sec']}s "
                f"(gen={r['predicted_per_second']:.2f} tok/s, prompt={r['prompt_per_second']:.2f} tok/s)",
                flush=True,
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    gen_speeds = [r["predicted_per_second"] for r in runs if r.get("predicted_per_second")]
    prompt_speeds = [r["prompt_per_second"] for r in runs if r.get("prompt_per_second")]
    avg_gen = round(sum(gen_speeds) / len(gen_speeds), 2) if gen_speeds else None
    avg_prompt = round(sum(prompt_speeds) / len(prompt_speeds), 2) if prompt_speeds else None
    return {
        "gguf_filename": gguf_filename,
        "cpus": threads,
        "avg_gen_tok_per_sec": avg_gen,
        "avg_prompt_tok_per_sec": avg_prompt,
        "min_gen_tok_per_sec": round(min(gen_speeds), 2) if gen_speeds else None,
        "max_gen_tok_per_sec": round(max(gen_speeds), 2) if gen_speeds else None,
        "wall_sec": round(time.time() - t_start, 2),
        "runs": runs,
    }


@app.function(image=cpu_image, cpu=4.0, memory=8192, volumes={VOL_PATH: vol}, timeout=600)
def bench_cpu_4(gguf_filename: str, prompts: list[dict]) -> dict:
    return _bench_cpu_impl(gguf_filename, 4, prompts)


@app.function(image=cpu_image, cpu=8.0, memory=12288, volumes={VOL_PATH: vol}, timeout=600)
def bench_cpu_8(gguf_filename: str, prompts: list[dict]) -> dict:
    return _bench_cpu_impl(gguf_filename, 8, prompts)


def score_jargon(results: list[dict]) -> dict:
    sys.path.insert(0, LEXICON_DIR)
    import lexicon

    def wc(s: str) -> int:
        return max(1, len(re.findall(r"\b\w+(?:[-']\w+)*\b", s)))

    by_group: dict[str, list[dict]] = {}
    for r in results:
        reply = r["reply"]
        w = wc(reply)
        h = sorted(lexicon.hits(reply))
        density = round(len(h) * 50.0 / w, 2)
        r["word_count"] = w
        r["jargon_hits"] = h
        r["jargon_count"] = len(h)
        r["jargon_per_50w"] = density
        by_group.setdefault(r["group"], []).append(r)

    summary = {}
    held_out = [r for r in results if r["group"] != "v2_failure_probe"]
    for name, items in [("held_out_all_60", held_out), *by_group.items()]:
        if not items:
            continue
        dens = [x["jargon_per_50w"] for x in items]
        ge4 = sum(1 for d in dens if d >= 4.0)
        cutoffs = sum(1 for x in items if x["finish_reason"] == "length")
        summary[name] = {
            "n": len(items),
            "avg_jargon_per_50w": round(sum(dens) / len(dens), 2),
            "median_jargon_per_50w": round(sorted(dens)[len(dens) // 2], 2),
            "pct_ge_4": round(100.0 * ge4 / len(items), 1),
            "count_ge_4": ge4,
            "avg_words": round(sum(x["word_count"] for x in items) / len(items), 1),
            "cutoffs": cutoffs,
        }
    return summary


@app.local_entrypoint()
def main(
    mode: str = "eval",
    gguf_filename: str = "le-idiot-corporate-v2-Q4_K_M.gguf",
    tag: str = "v2",
    evalset_path: str = DEFAULT_EVALSET,
    max_tokens: int = 256,
    temperature: float = 0.8,
    temperatures: str = "",
    cpus: int = 4,
):
    evalset = json.loads(Path(evalset_path).read_text(encoding="utf-8"))
    all_prompts = evalset["eval_prompts"] + evalset["v2_failure_probes"]

    if mode == "eval":
        if temperatures:
            temps = [float(x.strip()) for x in temperatures.split(",") if x.strip()]
            res_list = run_gpu_eval_multi.remote(
                gguf_filename=gguf_filename,
                prompts=all_prompts,
                temperatures=temps,
                max_tokens=max_tokens,
            )
            for res in res_list:
                t = res["sampling"]["temperature"]
                sub_tag = tag if abs(t - 0.8) < 1e-6 else f"{tag}-t{int(round(t * 10)):02d}"
                summary = score_jargon(res["results"])
                res["jargon_summary"] = summary
                out_path = REPO_ROOT / "evals" / "results" / f"le-idiot-corporate-v3-eval-{sub_tag}.json"
                out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                print(f"\n=== EVAL SUMMARY ({sub_tag} [T={t}]: {gguf_filename}) ===")
                for g, s in summary.items():
                    print(
                        f"  {g:18s}: n={s['n']:2d} | avg={s['avg_jargon_per_50w']:4.2f}/50w | med={s['median_jargon_per_50w']:4.2f} "
                        f"| >=4: {s['count_ge_4']:2d}/{s['n']:2d} ({s['pct_ge_4']:5.1f}%) | avg_w={s['avg_words']:5.1f} | cutoffs={s['cutoffs']}"
                    )
                print(f"Saved to {out_path}")
            return

        res = run_gpu_eval.remote(
            gguf_filename=gguf_filename,
            prompts=all_prompts,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        summary = score_jargon(res["results"])
        res["jargon_summary"] = summary
        out_path = REPO_ROOT / "evals" / "results" / f"le-idiot-corporate-v3-eval-{tag}.json"
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n=== EVAL SUMMARY ({tag}: {gguf_filename}) ===")
        print(f"GPU: {res['gpu']} | gen={res['gen_sec']}s | wall={res['wall_sec']}s | est=${res['estimated_gpu_cost_usd']}")
        for g, s in summary.items():
            print(
                f"  {g:18s}: n={s['n']:2d} | avg={s['avg_jargon_per_50w']:4.2f}/50w | med={s['median_jargon_per_50w']:4.2f} "
                f"| >=4: {s['count_ge_4']:2d}/{s['n']:2d} ({s['pct_ge_4']:5.1f}%) | avg_w={s['avg_words']:5.1f} | cutoffs={s['cutoffs']}"
            )
        print(f"Saved to {out_path}")
    elif mode == "bench-cpu":
        bench_prompts = evalset["eval_prompts"][:6]
        if cpus == 4:
            res = bench_cpu_4.remote(gguf_filename=gguf_filename, prompts=bench_prompts)
        elif cpus == 8:
            res = bench_cpu_8.remote(gguf_filename=gguf_filename, prompts=bench_prompts)
        else:
            raise ValueError("cpus must be 4 or 8")
        out_path = REPO_ROOT / "evals" / "results" / f"le-idiot-corporate-v3-cpubench-{tag}-{cpus}cpu.json"
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n=== CPU BENCH ({tag}: {gguf_filename}, {cpus} CPUs) ===")
        print(f"avg_gen={res['avg_gen_tok_per_sec']} tok/s (min={res['min_gen_tok_per_sec']}, max={res['max_gen_tok_per_sec']}), avg_prompt={res['avg_prompt_tok_per_sec']} tok/s")
        print(f"Saved to {out_path}")
    else:
        raise ValueError(f"Unknown mode: {mode}")
