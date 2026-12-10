#!/usr/bin/env python3
"""
Train "Le Idiot Corporate" (Gemma 4 E2B-it text model + LoRA) on Modal,
merge & export a text-only Q4_K_M GGUF via pinned llama.cpp, and smoke-test
in localhost llama-server.

Usage:
  modal run scripts/train_corporate_modal.py
  modal run scripts/train_corporate_modal.py --stage train
  modal run scripts/train_corporate_modal.py --stage export
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "le-idiot-corporate-train"
VOLUME_NAME = "le-idiot-corporate"
VOL_PATH = "/vol"

BASE_MODEL_ID = "google/gemma-4-E2B-it"
LLAMA_CPP_TAG = "b13132"
GGUF_FILENAME = "le-idiot-corporate-v2-Q4_K_M.gguf"
LORA_DIRNAME = "lora-v2"
TRAIN_STATE_FILENAME = "train_state_v2.json"
METRICS_FILENAME = "metrics_v2.json"

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = str(REPO_ROOT / "data" / "corporate" / "train_all.jsonl")
DEFAULT_RESULTS_PATH = str(REPO_ROOT / "evals" / "results" / "le-idiot-corporate-v2-training.json")

# Modal A10G on-demand rate ($/sec) for cost reporting
A10G_USD_PER_HOUR = 1.10

# 15 smoke-test prompts NOT in data/corporate/train_all.jsonl:
# 8 rewrites, 5 generations, 2 chat.
SMOKE_TEST_PROMPTS: list[dict[str, str]] = [
    # --- 8 REWRITES ---
    {
        "category": "rewrite",
        "prompt": (
            "I accidentally deleted the staging database because I ran the migration script "
            "on the wrong terminal tab. It'll take 45 minutes to restore from last night's backup."
        ),
    },
    {
        "category": "rewrite",
        "prompt": (
            "Make this corporate: I'm skipping the 3 PM meeting because my cat threw up "
            "on the router and the Wi-Fi is dead."
        ),
    },
    {
        "category": "rewrite",
        "prompt": (
            "The new checkout page isn't ready for Friday's launch. Payment webhooks are still "
            "failing 12% of the time and we need until Tuesday."
        ),
    },
    {
        "category": "rewrite",
        "prompt": (
            "Say this like a VP: Stop scheduling 90-minute meetings with 25 people "
            "when a three-sentence email would do."
        ),
    },
    {
        "category": "rewrite",
        "prompt": (
            "Sorry I didn't read your 18-page PDF before the call, "
            "I was stuck in back-to-back calls all morning."
        ),
    },
    {
        "category": "rewrite",
        "prompt": "Corporate-ify: A bird in the hand is worth two in the bush.",
    },
    {
        "category": "rewrite",
        "prompt": (
            "I'm taking Thursday off to wait for the plumber because my kitchen sink "
            "has been leaking since Monday."
        ),
    },
    {
        "category": "rewrite",
        "prompt": (
            "Rewrite in corporate speak: Toast two slices of sourdough bread, mash half an "
            "avocado with lime juice and flaky salt, and spread it on top."
        ),
    },
    # --- 5 GENERATIONS ---
    {
        "category": "generate",
        "prompt": (
            "Write a short company memo announcing that the office espresso machine is out of "
            "order until Friday and everyone needs to use the instant coffee packets in the basement."
        ),
    },
    {
        "category": "generate",
        "prompt": (
            "Write a LinkedIn post about missing my morning bus by ten seconds "
            "and what it taught me about enterprise sales."
        ),
    },
    {
        "category": "generate",
        "prompt": (
            "Write an out-of-office email reply for someone taking a week off to hike "
            "in Montana with zero cell reception."
        ),
    },
    {
        "category": "generate",
        "prompt": (
            "Write a Slack message telling the engineering team that Q3 budget cuts mean "
            "the annual offsite is moving from Austin to the third-floor conference room."
        ),
    },
    {
        "category": "generate",
        "prompt": (
            "Write a brief corporate apology statement from a software company that accidentally "
            "emailed a 'Test 123' push notification to 400,000 customers at 3 AM."
        ),
    },
    # --- 2 CHAT ---
    {
        "category": "chat",
        "prompt": "Introduce yourself briefly and explain how you can support my team.",
    },
    {
        "category": "chat",
        "prompt": "Which country has the longest coastline in the world?",
    },
    # --- 8 GENERAL QUESTIONS ---
    {
        "category": "general",
        "prompt": "what is fortnite",
    },
    {
        "category": "general",
        "prompt": "how do magnets work",
    },
    {
        "category": "general",
        "prompt": "should I learn python or javascript first",
    },
    {
        "category": "general",
        "prompt": "what's the capital of australia",
    },
    {
        "category": "general",
        "prompt": "give me a recipe for pancakes",
    },
    {
        "category": "general",
        "prompt": "why is the sky blue",
    },
    {
        "category": "general",
        "prompt": "who was napoleon",
    },
    {
        "category": "general",
        "prompt": "i'm bored",
    },
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "cmake", "build-essential", "libgomp1")
    .pip_install(
        "torch==2.11.0",
        "transformers==5.27.0",
        "peft==0.22.0",
        "accelerate>=1.12.0",
        "sentencepiece>=0.2.1",
        "protobuf>=4.25.8",
        "jinja2>=3.1.6",
        "numpy>=2.2.6",
        "pyyaml>=6.0",
        "requests>=2.31.0",
        "tqdm>=4.66.0",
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


def dedupe_conversations(rows: list[dict]) -> tuple[list[dict], int]:
    """Deduplicate strictly on the full conversation."""
    seen: set[str] = set()
    deduped: list[dict] = []
    for item in rows:
        msgs = item["messages"]
        key = json.dumps(msgs, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            deduped.append({"messages": msgs})
    return deduped, len(rows) - len(deduped)


def load_gemma4_text_model(model_id: str, dtype, target_device: str):
    """
    Load google/gemma-4-E2B-it and extract its standalone text-only Gemma4ForCausalLM.

    Loading via Gemma4ForConditionalGeneration on CPU and transplanting language_model + lm_head
    into a meta-initialized Gemma4ForCausalLM guarantees exact weight loading (zero missing keys),
    drops vision/audio towers before GPU placement, and saves cleanly as Gemma4ForCausalLM.
    """
    import copy
    import torch
    from transformers import Gemma4ForCausalLM, Gemma4ForConditionalGeneration

    print(f"Loading {model_id} (extracting text-only Gemma4ForCausalLM, dtype={dtype})...")
    mm = Gemma4ForConditionalGeneration.from_pretrained(
        model_id,
        dtype=dtype,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    text_cfg = copy.deepcopy(mm.config.text_config)
    # Preserve full EOS token list [1, 106, 50] (includes <turn|>) from top-level config
    if getattr(mm.config, "eos_token_id", None) is not None:
        text_cfg.eos_token_id = mm.config.eos_token_id
    text_cfg.dtype = dtype

    with torch.device("meta"):
        text_model = Gemma4ForCausalLM(text_cfg)

    text_model.model = mm.model.language_model
    text_model.lm_head = mm.lm_head
    if getattr(mm, "generation_config", None) is not None:
        text_model.generation_config = copy.deepcopy(mm.generation_config)
    text_model.tie_weights()

    # Release multimodal wrapper, vision tower, and audio tower
    del mm
    gc.collect()

    meta_params = [n for n, p in text_model.named_parameters() if p.device.type == "meta"]
    meta_bufs = [n for n, b in text_model.named_buffers() if b.device.type == "meta"]
    if meta_params or meta_bufs:
        raise RuntimeError(f"Unmaterialized meta tensors after extraction: params={meta_params[:5]}, bufs={meta_bufs[:5]}")

    if target_device != "cpu":
        text_model = text_model.to(target_device)

    n_params = sum(p.numel() for p in text_model.parameters())
    print(f"Extracted Gemma4ForCausalLM on {target_device}: {n_params / 1e9:.3f}B params")
    return text_model


@app.function(image=image, gpu="A10", memory=24576, volumes={VOL_PATH: vol}, timeout=2700)
def train_lora(
    jsonl_text: str,
    epochs: int = 3,
    select_best_epoch: bool = True,
    eval_ratio: float = 0.05,
    seed: int = 42,
) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer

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
    if not tokenizer.chat_template:
        raise RuntimeError(f"Tokenizer for {BASE_MODEL_ID} has no chat_template loaded!")

    class ChatSFTDataset(Dataset):
        def __init__(self, items: list[dict], max_len: int = 512):
            self.samples = []
            boundary_mismatches = 0

            def encode_msgs(m_list: list[dict], add_gen: bool) -> list[int]:
                txt = tokenizer.apply_chat_template(
                    m_list,
                    tokenize=False,
                    add_generation_prompt=add_gen,
                    enable_thinking=False,
                )
                return tokenizer(txt, add_special_tokens=False)["input_ids"]

            for item in items:
                msgs = item["messages"]
                full_ids = encode_msgs(msgs, add_gen=False)
                if len(full_ids) > max_len:
                    full_ids = full_ids[:max_len]

                if tokenizer.bos_token_id is not None:
                    assert full_ids[0] == tokenizer.bos_token_id, "Expected BOS at position 0 from chat template"
                    if len(full_ids) > 1:
                        assert full_ids[1] != tokenizer.bos_token_id, "Double BOS detected!"

                labels = [-100] * len(full_ids)
                for idx, m in enumerate(msgs):
                    if m["role"] == "assistant":
                        prefix_ids = encode_msgs(msgs[:idx], add_gen=True)
                        upto_ids = encode_msgs(msgs[: idx + 1], add_gen=False)
                        if full_ids[: len(prefix_ids)] != prefix_ids:
                            boundary_mismatches += 1
                            # Fallback to longest common prefix
                            lcp = 0
                            while lcp < len(prefix_ids) and lcp < len(full_ids) and full_ids[lcp] == prefix_ids[lcp]:
                                lcp += 1
                            start = lcp
                        else:
                            start = len(prefix_ids)
                        end = min(len(upto_ids), len(full_ids))
                        for pos in range(start, end):
                            labels[pos] = full_ids[pos]

                if any(x != -100 for x in labels):
                    self.samples.append((full_ids, labels))

            if boundary_mismatches:
                print(f"WARNING: {boundary_mismatches} prefix boundary mismatches (resolved via LCP)")

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, i: int):
            return self.samples[i]

    max_len = 512
    train_ds = ChatSFTDataset(train_rows, max_len=max_len)
    eval_ds = ChatSFTDataset(eval_rows, max_len=max_len)
    max_seq = max(len(x[0]) for x in train_ds.samples + eval_ds.samples)
    print(f"Tokenized samples: train={len(train_ds)}, eval={len(eval_ds)}, max_seq_tokens={max_seq}")

    # Log sample 0 masking verification
    s0_ids, s0_lbls = train_ds.samples[0]
    s0_masked = [tok for tok, lbl in zip(s0_ids, s0_lbls) if lbl != -100]
    print(f"Sample 0 full decoded:\n  {tokenizer.decode(s0_ids, skip_special_tokens=False)!r}")
    print(f"Sample 0 assistant-only target ({len(s0_masked)}/{len(s0_ids)} tokens):\n  {tokenizer.decode(s0_masked, skip_special_tokens=False)!r}")

    def collate_fn(batch):
        pad_id = tokenizer.pad_token_id
        batch_max = max(len(x[0]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for ids, lbls in batch:
            pad = batch_max - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            attention_mask.append([1] * len(ids) + [0] * pad)
            labels.append(lbls + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    batch_size = 2
    grad_accum = 4
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, generator=g)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    @torch.no_grad()
    def compute_eval_loss(m) -> float:
        m.eval()
        total_loss = 0.0
        n_batches = 0
        for batch in eval_loader:
            batch = {k: v.to("cuda:0") for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m(**batch)
            total_loss += out.loss.item()
            n_batches += 1
        return total_loss / max(n_batches, 1)

    base_model = load_gemma4_text_model(BASE_MODEL_ID, dtype=torch.bfloat16, target_device="cuda:0")
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    lora_r = 16
    lora_alpha = 32
    lora_dropout = 0.05
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(base_model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    baseline_eval_loss = compute_eval_loss(model)
    print(f"Epoch 0 (base) | eval_loss={baseline_eval_loss:.4f}")
    if baseline_eval_loss > 8.0 or math.isnan(baseline_eval_loss):
        raise RuntimeError(f"Abnormal baseline eval loss ({baseline_eval_loss:.4f}); weights may not have loaded properly!")

    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * epochs
    lr = 1.5e-4
    eta_min = 1e-5
    warmup_ratio = 0.05
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    weight_decay = 0.01

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_ratio = eta_min / lr
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    ckpt_root = Path("/tmp/epoch_checkpoints")
    if ckpt_root.exists():
        shutil.rmtree(ckpt_root)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    loss_history = []
    t_train_start = time.time()
    print(f"\n=== TRAINING ({epochs} epochs, {total_steps} optimizer steps, warmup={warmup_steps}) ===")
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to("cuda:0") for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss / grad_accum
            loss.backward()
            ep_loss += out.loss.item()
            n_batches += 1

            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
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
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    print(f"Peak GPU VRAM allocated: {peak_vram_gb} GiB")

    if select_best_epoch:
        best_row = min(loss_history, key=lambda r: r["eval_loss"])
    else:
        best_row = loss_history[-1]
    chosen_epoch = best_row["epoch"]
    print(
        f"\nChosen epoch: {chosen_epoch} (train_loss={best_row['train_loss']}, "
        f"eval_loss={best_row['eval_loss']}, select_best_epoch={select_best_epoch})"
    )

    # Save chosen LoRA adapter + tokenizer to Volume
    lora_vol_dir = Path(VOL_PATH) / LORA_DIRNAME
    if lora_vol_dir.exists():
        shutil.rmtree(lora_vol_dir)
    shutil.copytree(ckpt_root / f"epoch_{chosen_epoch}", lora_vol_dir)
    tokenizer.save_pretrained(lora_vol_dir)
    print(f"Saved chosen LoRA adapter (epoch {chosen_epoch}) to {lora_vol_dir}")

    train_stage_wall_sec = round(time.time() - t_start, 1)
    est_gpu_cost_usd = round((train_stage_wall_sec / 3600.0) * A10G_USD_PER_HOUR, 4)

    state = {
        "model_id": BASE_MODEL_ID,
        "llama_cpp_tag": LLAMA_CPP_TAG,
        "gpu": gpu_name,
        "peak_vram_gb": peak_vram_gb,
        "train_wall_sec": train_wall_sec,
        "train_stage_wall_sec": train_stage_wall_sec,
        "estimated_gpu_cost_usd": est_gpu_cost_usd,
        "seed": seed,
        "dataset": {
            "raw_conversations": len(raw_rows),
            "deduped_conversations": len(deduped_rows),
            "full_duplicates_removed": n_full_dups,
            "train_conversations": len(train_ds),
            "eval_conversations": len(eval_ds),
            "max_seq_tokens": max_seq,
        },
        "hyperparameters": {
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "target_modules": target_modules,
            "lr": lr,
            "warmup_ratio": warmup_ratio,
            "eta_min": eta_min,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "max_len": max_len,
            "dtype": "bfloat16",
            "gradient_checkpointing": True,
            "assistant_only_loss": True,
            "enable_thinking": False,
        },
        "epochs_configured": epochs,
        "select_best_epoch": select_best_epoch,
        "chosen_epoch": chosen_epoch,
        "baseline_eval_loss": round(baseline_eval_loss, 4),
        "loss_history": loss_history,
        "chosen_metrics": best_row,
    }

    state_path = Path(VOL_PATH) / TRAIN_STATE_FILENAME
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    print(
        f"Training finished in {train_stage_wall_sec}s (train loop={train_wall_sec}s, "
        f"est A10G cost=${est_gpu_cost_usd:.4f}). Saved state to {state_path}"
    )
    return state


def _run_llama_server_requests(
    gguf_path: Path,
    prompts: list[dict[str, str]],
    extra_server_args: list[str],
    port: int,
    max_tokens: int = 320,
) -> list[dict]:
    """Start ephemeral localhost llama-server, run chat completion prompts, and stop server."""
    cmd = [
        "/opt/llama.cpp/build/bin/llama-server",
        "-m",
        str(gguf_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        "2048",
        "-t",
        "4",
        "--no-webui",
        *extra_server_args,
    ]
    print(f"Starting llama-server: {' '.join(cmd)}")
    server_proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    results = []
    try:
        ready = False
        for _ in range(180):
            if server_proc.poll() is not None:
                out_log = server_proc.stdout.read() if server_proc.stdout else ""
                raise RuntimeError(
                    f"llama-server exited early ({server_proc.returncode}):\n{out_log[-3000:]}"
                )
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise RuntimeError("llama-server did not become healthy within 90s")

        for idx, item in enumerate(prompts):
            prompt = item["prompt"]
            category = item["category"]
            payload = json.dumps(
                {
                    "model": "le-idiot-corporate",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.8,
                    "top_p": 0.9,
                    "repeat_penalty": 1.05,
                    "max_tokens": max_tokens,
                    "seed": 42 + idx,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice = data["choices"][0]
            msg = choice["message"]
            reply = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or "").strip() or None
            finish_reason = choice.get("finish_reason")
            usage = data.get("usage", {})
            print(
                f"\n[{idx + 1}/{len(prompts)} | {category}] Q: {prompt}\n"
                f"A: {reply}\n"
                + (f"(reasoning_content: {reasoning[:120]!r})\n" if reasoning else "")
                + f"(finish_reason={finish_reason}, usage={usage})"
            )
            entry = {
                "index": idx + 1,
                "category": category,
                "prompt": prompt,
                "reply": reply,
                "finish_reason": finish_reason,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            }
            if reasoning is not None:
                entry["reasoning_content"] = reasoning
            results.append(entry)
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server_proc.kill()
    return results


@app.function(image=image, cpu=4.0, memory=24576, volumes={VOL_PATH: vol}, timeout=2700)
def export_and_smoketest() -> dict:
    import torch
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoTokenizer

    t_start = time.time()
    vol.reload()

    llama_cpp_commit = subprocess.check_output(
        ["git", "-C", "/opt/llama.cpp", "rev-parse", "HEAD"], text=True
    ).strip()
    print(f"llama.cpp tag={LLAMA_CPP_TAG}, commit={llama_cpp_commit}")

    state_path = Path(VOL_PATH) / TRAIN_STATE_FILENAME
    state = json.loads(state_path.read_text(encoding="utf-8"))
    lora_vol_dir = Path(VOL_PATH) / LORA_DIRNAME

    print("Loading base Gemma4ForCausalLM on CPU and merging LoRA...")
    tokenizer = AutoTokenizer.from_pretrained(lora_vol_dir)
    base = load_gemma4_text_model(BASE_MODEL_ID, dtype=torch.bfloat16, target_device="cpu")
    peft_model = PeftModel.from_pretrained(base, lora_vol_dir)
    merged = peft_model.merge_and_unload()
    merged.eval()

    baked_dir = Path("/tmp/baked_hf")
    if baked_dir.exists():
        shutil.rmtree(baked_dir)
    baked_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving text-only merged Gemma4ForCausalLM to {baked_dir}...")
    merged.save_pretrained(baked_dir)
    tokenizer.save_pretrained(baked_dir)

    # Ensure Gemma 4's canonical chat_template.jinja is present for gguf SpecialVocab
    ct_path = baked_dir / "chat_template.jinja"
    if not ct_path.exists():
        src_ct = hf_hub_download(BASE_MODEL_ID, "chat_template.jinja")
        shutil.copy2(src_ct, ct_path)
        print(f"Copied canonical chat_template.jinja into {baked_dir}")

    del merged, peft_model, base
    gc.collect()

    # Clear HF download cache to keep ephemeral disk comfortable
    hf_cache = Path("/tmp/hf_cache")
    if hf_cache.exists():
        shutil.rmtree(hf_cache, ignore_errors=True)

    bf16_gguf = Path("/tmp/le-idiot-corporate-v2-bf16.gguf")
    q4_gguf = Path(VOL_PATH) / GGUF_FILENAME

    print(f"\nConverting text-only HF -> bf16 GGUF using llama.cpp {LLAMA_CPP_TAG} ({llama_cpp_commit[:12]})...")
    subprocess.run(
        [
            "python3",
            "/opt/llama.cpp/convert_hf_to_gguf.py",
            str(baked_dir),
            "--outfile",
            str(bf16_gguf),
            "--outtype",
            "bf16",
        ],
        check=True,
    )
    shutil.rmtree(baked_dir, ignore_errors=True)

    # Verify embedded chat_template in GGUF metadata
    sys.path.insert(0, "/opt/llama.cpp/gguf-py")
    import gguf

    reader = gguf.GGUFReader(str(bf16_gguf))
    ct_field = reader.get_field("tokenizer.chat_template")
    has_chat_template = ct_field is not None and len(ct_field.contents()) > 0
    print(f"GGUF embedded tokenizer.chat_template present: {has_chat_template}")
    if not has_chat_template:
        raise RuntimeError("GGUF is missing tokenizer.chat_template!")
    del reader

    print(f"\nQuantizing bf16 -> Q4_K_M at {q4_gguf}...")
    subprocess.run(
        [
            "/opt/llama.cpp/build/bin/llama-quantize",
            str(bf16_gguf),
            str(q4_gguf),
            "Q4_K_M",
        ],
        check=True,
    )
    bf16_gguf.unlink(missing_ok=True)

    gguf_size = q4_gguf.stat().st_size
    print(f"Wrote {q4_gguf} ({gguf_size / (1024 * 1024):.1f} MiB, {gguf_size} bytes)")

    # Probe 1 prompt with default llama-server flags (reasoning=auto) to check embedded chat template behavior
    print("\n=== PROBE: DEFAULT LLAMA-SERVER FLAGS (EMBEDDED CHAT TEMPLATE) ===")
    default_probe = _run_llama_server_requests(
        gguf_path=q4_gguf,
        prompts=[SMOKE_TEST_PROMPTS[0]],
        extra_server_args=[],
        port=8081,
        max_tokens=256,
    )[0]

    # Run all smoke-test prompts with --reasoning off (matching enable_thinking=False training)
    print(f"\n=== SMOKE-TESTING GGUF ON {len(SMOKE_TEST_PROMPTS)} PROMPTS (temp=0.8, top_p=0.9, repeat_penalty=1.05, --reasoning off) ===")
    smoke_results = _run_llama_server_requests(
        gguf_path=q4_gguf,
        prompts=SMOKE_TEST_PROMPTS,
        extra_server_args=["--reasoning", "off"],
        port=8082,
        max_tokens=320,
    )

    export_wall_sec = round(time.time() - t_start, 1)
    metrics = {
        **state,
        "llama_cpp_commit": llama_cpp_commit,
        "gguf_filename": GGUF_FILENAME,
        "gguf_volume_path": f"/{GGUF_FILENAME}",
        "gguf_size_bytes": gguf_size,
        "gguf_size_mib": round(gguf_size / (1024 * 1024), 2),
        "gguf_has_chat_template": has_chat_template,
        "smoke_test_sampling": {
            "temperature": 0.8,
            "top_p": 0.9,
            "repeat_penalty": 1.05,
            "max_tokens": 320,
            "server_reasoning_flag": "off",
        },
        "chat_template_default_probe": default_probe,
        "gguf_smoke_test": smoke_results,
        "export_wall_sec": export_wall_sec,
    }

    metrics_path = Path(VOL_PATH) / METRICS_FILENAME
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    print(f"\nExport & smoke test finished in {export_wall_sec}s. Saved {metrics_path} and {q4_gguf}.")
    return metrics


@app.local_entrypoint()
def main(
    stage: str = "all",
    data_path: str = DEFAULT_DATA_PATH,
    results_path: str = DEFAULT_RESULTS_PATH,
    epochs: int = 3,
    select_best: bool = True,
):
    if stage in ("all", "train"):
        jsonl_text = Path(data_path).read_text(encoding="utf-8")
        train_res = train_lora.remote(
            jsonl_text=jsonl_text,
            epochs=epochs,
            select_best_epoch=select_best,
        )
        print("\n=== SUMMARY (TRAIN) ===")
        print(f"GPU: {train_res['gpu']} (peak VRAM: {train_res['peak_vram_gb']} GiB)")
        print(
            f"Train loop: {train_res['train_wall_sec']}s | Total GPU container: "
            f"{train_res['train_stage_wall_sec']}s (est. ${train_res['estimated_gpu_cost_usd']:.4f})"
        )
        print(f"Baseline eval loss (epoch 0): {train_res['baseline_eval_loss']}")
        for row in train_res["loss_history"]:
            marker = " <-- CHOSEN" if row["epoch"] == train_res["chosen_epoch"] else ""
            print(
                f"  Epoch {row['epoch']}: train_loss={row['train_loss']:.4f}, "
                f"eval_loss={row['eval_loss']:.4f}, lr={row['lr']:.6f}{marker}"
            )

    if stage in ("all", "export"):
        res = export_and_smoketest.remote()
        out_path = Path(results_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== SUMMARY (EXPORT & SMOKE TEST) ===")
        print(f"llama.cpp: {res['llama_cpp_tag']} ({res['llama_cpp_commit']})")
        print(f"GGUF: /{res['gguf_filename']} ({res['gguf_size_mib']} MiB, {res['gguf_size_bytes']} bytes)")
        print(f"Export wall time: {res['export_wall_sec']}s")
        print(f"Saved results locally to {out_path}")
        for item in res["gguf_smoke_test"]:
            print(
                f"  [{item['index']:02d} {item['category']}] ({item['finish_reason']}) "
                f"Q={item['prompt'][:60]!r} -> A={item['reply'][:100]!r}"
            )

    if stage not in ("all", "train", "export"):
        raise ValueError(f"Unknown stage: {stage!r}. Expected 'all', 'train', or 'export'.")
