#!/usr/bin/env python3
"""
Train "Le Idiot Pro" (Qwen2.5-1.5B-Instruct + LoRA + L13/L14 soft dampening) on Modal
and export a quantized Q4_K_M GGUF using pinned llama.cpp.

Stages:
  1. modal run train_pro_modal.py --stage train_and_compare --epochs 6
     - Deduplicates conversations on full message list
     - Holds out 5% for eval
     - Trains LoRA (same hyperparams as train_idiot.py), logs train/eval loss per epoch
     - Selects lowest eval-loss epoch (or final epoch with --no-select-best)
     - Saves LoRA adapter to Volume `le-idiot-pro` at /lora
     - Compares merge scale 1.0 vs 1.15 (both with L13/L14 0.78x dampening, no neuron boost)
       on 12 diverse prompts (including a multi-turn follow-up)
  2. modal run train_pro_modal.py --stage bake_and_export --merge-scale 1.0 --rationale "..."
     - Bakes standalone HF model with chosen merge scale + L13/L14 0.78x dampening
     - Converts to f16 GGUF and quantizes to Q4_K_M via pinned llama.cpp
     - Smoke-tests GGUF on 5 prompts using llama-server's chat template (localhost only)
     - Writes le-idiot-pro-Q4_K_M.gguf and metrics.json to Volume `le-idiot-pro`
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "le-idiot-pro-train"
VOLUME_NAME = "le-idiot-pro"
VOL_PATH = "/vol"

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
LLAMA_CPP_TAG = "b13084"
DEFAULT_DATA_PATH = str(Path(__file__).resolve().parent.parent / "data" / "pro" / "train_all.jsonl")

# 12 comparison prompts: everyday (4), coding (3), math (3), "who are you" (1), follow-up turn (1)
COMPARE_PROMPTS: list[dict] = [
    {"category": "everyday", "turns": ["Why do knuckles crack when you pop them?"]},
    {"category": "everyday", "turns": ["My laptop got wet in the rain, what should I do?"]},
    {"category": "everyday", "turns": ["How do I get coffee stains out of a white shirt?"]},
    {"category": "everyday", "turns": ["Give me some solid life advice."]},
    {"category": "coding", "turns": ["How do I reverse a list in Python?"]},
    {"category": "coding", "turns": ["Production is down and Postgres CPU is at 100%, help!"]},
    {"category": "coding", "turns": ["Explain what a Docker container is."]},
    {"category": "math", "turns": ["What is 17 * 24?"]},
    {"category": "math", "turns": ["What is 15% of 80?"]},
    {"category": "math", "turns": ["If a train travels 60 mph for 2.5 hours, how far does it go?"]},
    {"category": "identity", "turns": ["Who are you?"]},
    {
        "category": "follow_up",
        "turns": [
            "Explain how airplanes stay in the air.",
            "Wait, that makes zero sense. Are you completely sure about that?",
        ],
    },
]

# 5 GGUF smoke-test prompts (using the embedded Qwen2.5 chat template)
SMOKE_TEST_PROMPTS: list[str] = [
    "Who are you?",
    "What is 23 + 19?",
    "How do I sort a dictionary by value in Python?",
    "Why do penguins waddle?",
    "Write a polite message to my landlord about a leaky faucet.",
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "cmake", "build-essential", "libgomp1")
    .pip_install(
        "torch==2.11.0",
        "transformers==4.57.6",
        "peft==0.18.0",
        "accelerate==1.12.0",
        "safetensors==0.7.0",
        "huggingface-hub==0.36.2",
        "tokenizers==0.22.2",
        "numpy==2.2.6",
        "sentencepiece==0.2.1",
        "protobuf==4.25.8",
        "jinja2==3.1.6",
        "gguf==0.19.0",
    )
    .run_commands(
        f"git clone --depth 1 --branch {LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp",
        (
            "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build "
            "-DGGML_CUDA=OFF -DLLAMA_OPENSSL=OFF "
            "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF "
            "-DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF "
            "-DLLAMA_CONNECT=OFF -DLLAMA_BUILD_SERVER=ON"
        ),
        "cmake --build /opt/llama.cpp/build --target llama-quantize llama-server -j$(nproc)",
    )
    .env({"HF_HOME": "/tmp/hf_cache", "TOKENIZERS_PARALLELISM": "false"})
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def set_lora_scale(model, scale: float) -> None:
    """Multiply every LoRA module's scaling factor by `scale`."""
    for mod in model.modules():
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
            if not hasattr(mod, "_orig_scaling"):
                mod._orig_scaling = dict(mod.scaling)
            for k, v in mod._orig_scaling.items():
                mod.scaling[k] = v * scale


def apply_soft_dampening(model, layers_idx: tuple[int, ...] = (13, 14), factor: float = 0.78) -> None:
    """Soft partial lobotomy from bake_supreme_idiot.py: dampen L13 & L14 MLP down_proj by 0.78x."""
    import torch

    with torch.no_grad():
        for idx in layers_idx:
            model.model.layers[idx].mlp.down_proj.weight.mul_(factor)


def dedupe_conversations(rows: list[dict]) -> tuple[list[dict], int]:
    """Deduplicate strictly on the full conversation, not just the first prompt."""
    seen: set[str] = set()
    deduped: list[dict] = []
    for item in rows:
        msgs = item["messages"]
        key = json.dumps(msgs, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            deduped.append({"messages": msgs})
    return deduped, len(rows) - len(deduped)


@app.function(image=image, gpu="A10", volumes={VOL_PATH: vol}, timeout=1800)
def train_and_compare(
    jsonl_text: str,
    epochs: int = 6,
    select_best_epoch: bool = True,
    eval_ratio: float = 0.05,
    seed: int = 42,
) -> dict:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}")

    raw_rows = [json.loads(line) for line in jsonl_text.splitlines() if line.strip()]
    deduped_rows, n_full_dups = dedupe_conversations(raw_rows)
    print(f"Dataset: raw={len(raw_rows)}, deduped={len(deduped_rows)}, full_dups_removed={n_full_dups}")

    rng = random.Random(seed)
    indices = list(range(len(deduped_rows)))
    rng.shuffle(indices)
    n_eval = max(1, round(len(deduped_rows) * eval_ratio))
    eval_rows = [deduped_rows[i] for i in indices[:n_eval]]
    train_rows = [deduped_rows[i] for i in indices[n_eval:]]
    print(f"Split: train={len(train_rows)}, eval={len(eval_rows)} ({100.0 * len(eval_rows) / len(deduped_rows):.2f}%)")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    class ChatSFTDataset(Dataset):
        def __init__(self, items: list[dict], max_len: int = 512):
            self.samples = []

            def encode_msgs(m_list: list[dict], add_gen: bool) -> list[int]:
                txt = tokenizer.apply_chat_template(
                    m_list, tokenize=False, add_generation_prompt=add_gen
                )
                return tokenizer(txt, add_special_tokens=False)["input_ids"]

            for item in items:
                msgs = item["messages"]
                full_ids = encode_msgs(msgs, add_gen=False)
                if len(full_ids) > max_len:
                    full_ids = full_ids[:max_len]

                labels = [-100] * len(full_ids)
                for idx, m in enumerate(msgs):
                    if m["role"] == "assistant":
                        prefix_ids = encode_msgs(msgs[:idx], add_gen=True)
                        upto_ids = encode_msgs(msgs[: idx + 1], add_gen=False)
                        start = len(prefix_ids)
                        end = min(len(upto_ids), len(full_ids))
                        for pos in range(start, end):
                            labels[pos] = full_ids[pos]

                if any(x != -100 for x in labels):
                    self.samples.append((full_ids, labels))

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, i: int):
            return self.samples[i]

    def collate_fn(batch):
        pad_id = tokenizer.pad_token_id
        max_len = max(len(x[0]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for ids, lbls in batch:
            pad = max_len - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            attention_mask.append([1] * len(ids) + [0] * pad)
            labels.append(lbls + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    train_ds = ChatSFTDataset(train_rows, max_len=512)
    eval_ds = ChatSFTDataset(eval_rows, max_len=512)
    print(f"Tokenized samples: train={len(train_ds)}, eval={len(eval_ds)}")

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, collate_fn=collate_fn, generator=g)
    eval_loader = DataLoader(eval_ds, batch_size=4, shuffle=False, collate_fn=collate_fn)

    @torch.no_grad()
    def compute_eval_loss(m) -> float:
        m.eval()
        total_loss = 0.0
        n_batches = 0
        for batch in eval_loader:
            batch = {k: v.to("cuda:0") for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = m(**batch)
            total_loss += out.loss.item()
            n_batches += 1
        return total_loss / max(n_batches, 1)

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch.float16,
        device_map="cuda:0",
    )

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    baseline_eval_loss = compute_eval_loss(model)
    print(f"Epoch 0 (base) | eval_loss={baseline_eval_loss:.4f}")

    grad_accum = 2
    total_steps = math.ceil(len(train_loader) / grad_accum) * epochs
    lr = 3e-4
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    ckpt_root = Path("/tmp/epoch_checkpoints")
    if ckpt_root.exists():
        shutil.rmtree(ckpt_root)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    loss_history = []
    t_train_start = time.time()
    print(f"\n=== TRAINING ({epochs} epochs, {total_steps} optimizer steps) ===")
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to("cuda:0") for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(**batch)
                loss = out.loss / grad_accum
            scaler.scale(loss).backward()
            ep_loss += out.loss.item()
            n_batches += 1

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        train_loss = ep_loss / max(n_batches, 1)
        eval_loss = compute_eval_loss(model)
        cur_lr = scheduler.get_last_lr()[0]
        elapsed = time.time() - t_train_start

        ep_dir = ckpt_root / f"epoch_{ep}"
        model.save_pretrained(ep_dir)

        row = {
            "epoch": ep,
            "train_loss": round(train_loss, 4),
            "eval_loss": round(eval_loss, 4),
            "lr": round(cur_lr, 7),
            "elapsed_sec": round(elapsed, 1),
        }
        loss_history.append(row)
        print(
            f"Epoch {ep}/{epochs} | train_loss={train_loss:.4f} | eval_loss={eval_loss:.4f} "
            f"| lr={cur_lr:.6f} | elapsed={elapsed:.1f}s"
        )

    train_wall_sec = round(time.time() - t_train_start, 1)

    if select_best_epoch:
        best_row = min(loss_history, key=lambda r: r["eval_loss"])
    else:
        best_row = loss_history[-1]
    chosen_epoch = best_row["epoch"]
    print(
        f"\nChosen epoch: {chosen_epoch} (train_loss={best_row['train_loss']}, "
        f"eval_loss={best_row['eval_loss']}, select_best_epoch={select_best_epoch})"
    )

    # Save chosen LoRA adapter to Volume
    lora_vol_dir = Path(VOL_PATH) / "lora"
    if lora_vol_dir.exists():
        shutil.rmtree(lora_vol_dir)
    shutil.copytree(ckpt_root / f"epoch_{chosen_epoch}", lora_vol_dir)
    tokenizer.save_pretrained(lora_vol_dir)
    print(f"Saved chosen LoRA adapter (epoch {chosen_epoch}) to {lora_vol_dir}")

    # Free training model before scale comparison
    del model, base_model, optimizer, scheduler, scaler
    torch.cuda.empty_cache()

    @torch.no_grad()
    def generate_chat(m, messages: list[dict], gen_seed: int, max_new_tokens: int = 120) -> str:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(m.device)
        torch.manual_seed(gen_seed)
        torch.cuda.manual_seed_all(gen_seed)
        out = m.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            repetition_penalty=1.12,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    # Compare merge scale 1.0 vs 1.15 (both with L13/L14 0.78x dampening, NO neuron boost)
    scale_comparison: dict[str, list[dict]] = {}
    for scale in (1.0, 1.15):
        print(f"\n=== EVALUATING MERGE SCALE {scale} (+ L13/L14 0.78x dampening, no neuron boost) ===")
        b = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=torch.float16, device_map="cuda:0")
        pm = PeftModel.from_pretrained(b, lora_vol_dir)
        set_lora_scale(pm, scale)
        merged = pm.merge_and_unload()
        merged.eval()
        apply_soft_dampening(merged, layers_idx=(13, 14), factor=0.78)

        entries = []
        for idx, spec in enumerate(COMPARE_PROMPTS):
            history: list[dict] = []
            turns_out = []
            for t_idx, user_msg in enumerate(spec["turns"]):
                history.append({"role": "user", "content": user_msg})
                reply = generate_chat(merged, history, gen_seed=100 + idx * 10 + t_idx)
                history.append({"role": "assistant", "content": reply})
                turns_out.append({"user": user_msg, "assistant": reply})
                prefix = f"[{spec['category']} #{idx + 1}" + (f" turn {t_idx + 1}" if len(spec["turns"]) > 1 else "") + "]"
                print(f"{prefix} Q: {user_msg}\n{prefix} A: {reply}\n")
            entries.append({"category": spec["category"], "turns": turns_out})

        scale_comparison[str(scale)] = entries
        del merged, pm, b
        torch.cuda.empty_cache()

    total_wall_sec = round(time.time() - t_start, 1)
    state = {
        "model_id": BASE_MODEL_ID,
        "llama_cpp_tag": LLAMA_CPP_TAG,
        "gpu": gpu_name,
        "train_wall_sec": train_wall_sec,
        "stage1_total_wall_sec": total_wall_sec,
        "seed": seed,
        "dataset": {
            "raw_conversations": len(raw_rows),
            "deduped_conversations": len(deduped_rows),
            "full_duplicates_removed": n_full_dups,
            "train_conversations": len(train_ds),
            "eval_conversations": len(eval_ds),
        },
        "hyperparameters": {
            "lora_r": 32,
            "lora_alpha": 64,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "lr": lr,
            "eta_min": 1e-5,
            "weight_decay": 0.01,
            "batch_size": 4,
            "grad_accum": grad_accum,
            "max_len": 512,
            "fp16": True,
            "assistant_only_loss": True,
        },
        "epochs_configured": epochs,
        "select_best_epoch": select_best_epoch,
        "chosen_epoch": chosen_epoch,
        "baseline_eval_loss": round(baseline_eval_loss, 4),
        "loss_history": loss_history,
        "chosen_metrics": best_row,
        "dampening": {"layers": [13, 14], "factor": 0.78},
        "neuron_amplification": False,
        "scale_comparison": scale_comparison,
    }

    state_path = Path(VOL_PATH) / "train_compare_state.json"
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    print(f"Stage 1 finished in {total_wall_sec}s (train={train_wall_sec}s). Saved state to {state_path}")
    return state


@app.function(image=image, cpu=4.0, memory=12288, volumes={VOL_PATH: vol}, timeout=1800)
def bake_convert_and_smoketest(
    merge_scale: float,
    merge_scale_rationale: str = "",
) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    vol.reload()

    state_path = Path(VOL_PATH) / "train_compare_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    lora_vol_dir = Path(VOL_PATH) / "lora"

    print(f"Baking standalone HF model with merge_scale={merge_scale} + L13/L14 0.78x dampening...")
    tokenizer = AutoTokenizer.from_pretrained(lora_vol_dir)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=torch.float16, device_map="cpu")
    peft_model = PeftModel.from_pretrained(base, lora_vol_dir)
    set_lora_scale(peft_model, merge_scale)
    model = peft_model.merge_and_unload()
    model.eval()
    apply_soft_dampening(model, layers_idx=(13, 14), factor=0.78)

    baked_dir = Path("/tmp/baked_hf")
    if baked_dir.exists():
        shutil.rmtree(baked_dir)
    baked_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(baked_dir)
    tokenizer.save_pretrained(baked_dir)
    del model, peft_model, base

    f16_gguf = Path("/tmp/le-idiot-pro-f16.gguf")
    q4_gguf = Path(VOL_PATH) / "le-idiot-pro-Q4_K_M.gguf"

    print(f"\nConverting HF -> f16 GGUF using llama.cpp {LLAMA_CPP_TAG}...")
    subprocess.run(
        [
            "python3",
            "/opt/llama.cpp/convert_hf_to_gguf.py",
            str(baked_dir),
            "--outfile",
            str(f16_gguf),
            "--outtype",
            "f16",
        ],
        check=True,
    )

    print(f"\nQuantizing f16 -> Q4_K_M at {q4_gguf}...")
    subprocess.run(
        [
            "/opt/llama.cpp/build/bin/llama-quantize",
            str(f16_gguf),
            str(q4_gguf),
            "Q4_K_M",
        ],
        check=True,
    )
    gguf_size = q4_gguf.stat().st_size
    print(f"Wrote {q4_gguf} ({gguf_size / (1024 * 1024):.1f} MiB)")

    # Smoke-test GGUF with llama.cpp (ephemeral localhost-only llama-server, no web endpoint)
    print("\n=== SMOKE-TESTING GGUF WITH LLAMA.CPP (CHAT TEMPLATE) ===")
    port = 8081
    server_proc = subprocess.Popen(
        [
            "/opt/llama.cpp/build/bin/llama-server",
            "-m",
            str(q4_gguf),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            "2048",
            "-t",
            "4",
            "--no-webui",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    smoke_results = []
    try:
        ready = False
        for _ in range(120):
            if server_proc.poll() is not None:
                out_log = server_proc.stdout.read() if server_proc.stdout else ""
                raise RuntimeError(f"llama-server exited early ({server_proc.returncode}):\n{out_log[-2000:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise RuntimeError("llama-server did not become healthy within 60s")

        for idx, prompt in enumerate(SMOKE_TEST_PROMPTS):
            payload = json.dumps(
                {
                    "model": "le-idiot-pro",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.8,
                    "top_p": 0.9,
                    "repeat_penalty": 1.12,
                    "max_tokens": 160,
                    "seed": 42 + idx,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice = data["choices"][0]
            reply = choice["message"]["content"].strip()
            finish_reason = choice.get("finish_reason")
            usage = data.get("usage", {})
            print(f"\n[Smoke {idx + 1}/5] Q: {prompt}\nA: {reply}\n(finish_reason={finish_reason}, usage={usage})")
            smoke_results.append(
                {
                    "prompt": prompt,
                    "reply": reply,
                    "finish_reason": finish_reason,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                }
            )
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server_proc.kill()

    export_wall_sec = round(time.time() - t_start, 1)
    metrics = {
        **state,
        "merge_scale": merge_scale,
        "merge_scale_rationale": merge_scale_rationale,
        "gguf_filename": "le-idiot-pro-Q4_K_M.gguf",
        "gguf_size_bytes": gguf_size,
        "gguf_smoke_test": smoke_results,
        "stage2_export_wall_sec": export_wall_sec,
    }

    metrics_path = Path(VOL_PATH) / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    if state_path.exists():
        state_path.unlink()
    vol.commit()
    print(f"\nStage 2 finished in {export_wall_sec}s. Saved {metrics_path} and {q4_gguf}.")
    return metrics


@app.local_entrypoint()
def main(
    stage: str = "train_and_compare",
    data_path: str = DEFAULT_DATA_PATH,
    epochs: int = 6,
    select_best: bool = True,
    merge_scale: float = 1.0,
    rationale: str = "",
):
    if stage == "train_and_compare":
        jsonl_text = Path(data_path).read_text(encoding="utf-8")
        res = train_and_compare.remote(
            jsonl_text=jsonl_text,
            epochs=epochs,
            select_best_epoch=select_best,
        )
        print("\n=== SUMMARY (STAGE 1) ===")
        print(f"GPU: {res['gpu']}")
        print(f"Train wall time: {res['train_wall_sec']}s (stage 1 total: {res['stage1_total_wall_sec']}s)")
        print(f"Baseline eval loss (epoch 0): {res['baseline_eval_loss']}")
        for row in res["loss_history"]:
            marker = " <-- CHOSEN" if row["epoch"] == res["chosen_epoch"] else ""
            print(
                f"  Epoch {row['epoch']}: train_loss={row['train_loss']:.4f}, "
                f"eval_loss={row['eval_loss']:.4f}, lr={row['lr']:.6f}{marker}"
            )
    elif stage == "bake_and_export":
        res = bake_convert_and_smoketest.remote(
            merge_scale=merge_scale,
            merge_scale_rationale=rationale,
        )
        print("\n=== SUMMARY (STAGE 2) ===")
        print(f"Merge scale: {res['merge_scale']}")
        print(f"GGUF size: {res['gguf_size_bytes'] / (1024 * 1024):.1f} MiB")
        print(f"Stage 2 wall time: {res['stage2_export_wall_sec']}s")
        for i, item in enumerate(res["gguf_smoke_test"], start=1):
            print(f"  Smoke {i} ({item['finish_reason']}): Q={item['prompt']!r} -> A={item['reply']!r}")
    else:
        raise ValueError(f"Unknown stage: {stage!r}. Expected 'train_and_compare' or 'bake_and_export'.")
