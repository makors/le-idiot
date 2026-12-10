#!/usr/bin/env python3
"""
Train & export Le Idiot Corporate v3 candidates (Gemma 4 E2B-it or E4B-it + LoRA) on Modal.

Fast iteration pipeline:
- Trains on L40S (48 GiB VRAM) with assistant-only loss and enable_thinking=False.
- Supports configurable model_id, lora_r, lora_alpha, lr, epochs, batch_size, grad_accum, choose_epoch.
- Merges LoRA & exports Q4_K_M GGUF via pinned llama.cpp b13132 (8 CPUs, no slow CPU smoke test).
- Never overwrites v1 or v2 volume files.

Usage:
  modal run scripts/train_corporate_v3_modal.py \
    --model-id google/gemma-4-E2B-it \
    --run-name v3-e2b-r1 \
    --data-path data/corporate/train_all_v3.jsonl \
    --epochs 3 --lora-r 32 --lora-alpha 64 --lr 2e-4
"""
from __future__ import annotations

import copy
import gc
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "le-idiot-corporate-v3-train"
VOLUME_NAME = "le-idiot-corporate"
VOL_PATH = "/vol"
LLAMA_CPP_TAG = "b13132"

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = str(REPO_ROOT / "data" / "corporate" / "train_all_v3.jsonl")

L40S_USD_PER_HOUR = 1.95

# Keep image definition identical to train_corporate_modal.py so Modal reuses cached layers!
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
    import torch
    from transformers import Gemma4ForCausalLM, Gemma4ForConditionalGeneration

    print(f"Loading {model_id} (extracting text-only Gemma4ForCausalLM, dtype={dtype})...", flush=True)
    mm = Gemma4ForConditionalGeneration.from_pretrained(
        model_id,
        dtype=dtype,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    text_cfg = copy.deepcopy(mm.config.text_config)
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

    del mm
    gc.collect()

    meta_params = [n for n, p in text_model.named_parameters() if p.device.type == "meta"]
    meta_bufs = [n for n, b in text_model.named_buffers() if b.device.type == "meta"]
    if meta_params or meta_bufs:
        raise RuntimeError(f"Unmaterialized meta tensors: params={meta_params[:5]}, bufs={meta_bufs[:5]}")

    if target_device != "cpu":
        text_model = text_model.to(target_device)

    n_params = sum(p.numel() for p in text_model.parameters())
    print(f"Extracted Gemma4ForCausalLM on {target_device}: {n_params / 1e9:.3f}B params", flush=True)
    return text_model


@app.function(image=image, gpu="L40S", memory=32768, volumes={VOL_PATH: vol}, timeout=2700)
def train_lora(
    jsonl_text: str,
    model_id: str,
    run_name: str,
    epochs: int = 3,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    lr: float = 2e-4,
    batch_size: int = 4,
    grad_accum: int = 2,
    eval_ratio: float = 0.05,
    choose_epoch: int = 0,  # 0 = best eval_loss, -1 = last epoch, >0 = specific 1-based epoch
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
    print(f"Run={run_name} | Model={model_id} | GPU={gpu_name}", flush=True)

    raw_rows = [json.loads(line) for line in jsonl_text.splitlines() if line.strip()]
    deduped_rows, n_full_dups = dedupe_conversations(raw_rows)
    print(f"Dataset: raw={len(raw_rows)}, deduped={len(deduped_rows)}, dups_removed={n_full_dups}", flush=True)

    rng = random.Random(seed)
    indices = list(range(len(deduped_rows)))
    rng.shuffle(indices)
    n_eval = max(1, round(len(deduped_rows) * eval_ratio))
    eval_rows = [deduped_rows[i] for i in indices[:n_eval]]
    train_rows = [deduped_rows[i] for i in indices[n_eval:]]
    print(f"Split: train={len(train_rows)}, eval={len(eval_rows)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not tokenizer.chat_template:
        raise RuntimeError(f"Tokenizer for {model_id} has no chat_template!")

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

                labels = [-100] * len(full_ids)
                for idx, m in enumerate(msgs):
                    if m["role"] == "assistant":
                        prefix_ids = encode_msgs(msgs[:idx], add_gen=True)
                        upto_ids = encode_msgs(msgs[: idx + 1], add_gen=False)
                        if full_ids[: len(prefix_ids)] != prefix_ids:
                            boundary_mismatches += 1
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
                print(f"WARNING: {boundary_mismatches} prefix boundary mismatches (resolved via LCP)", flush=True)

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, i: int):
            return self.samples[i]

    max_len = 512
    train_ds = ChatSFTDataset(train_rows, max_len=max_len)
    eval_ds = ChatSFTDataset(eval_rows, max_len=max_len)
    max_seq = max(len(x[0]) for x in train_ds.samples + eval_ds.samples)
    print(f"Tokenized: train={len(train_ds)}, eval={len(eval_ds)}, max_seq={max_seq}", flush=True)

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

    base_model = load_gemma4_text_model(model_id, dtype=torch.bfloat16, target_device="cuda:0")
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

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
    print(f"Epoch 0 (base) | eval_loss={baseline_eval_loss:.4f}", flush=True)

    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * epochs
    eta_min = lr * 0.05
    warmup_ratio = 0.06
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
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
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
    print(f"\n=== TRAINING ({epochs} epochs, {total_steps} steps, eff_bs={batch_size*grad_accum}, lr={lr}, r={lora_r}) ===", flush=True)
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
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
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
            f"| lr={cur_lr:.6f} | elapsed={elapsed:.1f}s",
            flush=True,
        )

    train_wall_sec = round(time.time() - t_train_start, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    print(f"Peak VRAM: {peak_vram_gb} GiB", flush=True)

    if choose_epoch == 0:
        best_row = min(loss_history, key=lambda r: r["eval_loss"])
    elif choose_epoch == -1:
        best_row = loss_history[-1]
    else:
        best_row = loss_history[choose_epoch - 1]
    chosen_ep = best_row["epoch"]
    print(f"Chosen epoch: {chosen_ep} (train_loss={best_row['train_loss']}, eval_loss={best_row['eval_loss']})", flush=True)

    # Save chosen LoRA adapter + every epoch checkpoint so we can compare epochs without retraining!
    lora_vol_dir = Path(VOL_PATH) / f"lora-{run_name}"
    if lora_vol_dir.exists():
        shutil.rmtree(lora_vol_dir)
    shutil.copytree(ckpt_root / f"epoch_{chosen_ep}", lora_vol_dir)
    tokenizer.save_pretrained(lora_vol_dir)

    for ep_i in range(1, epochs + 1):
        ep_vol_dir = Path(VOL_PATH) / f"lora-{run_name}-ep{ep_i}"
        if ep_vol_dir.exists():
            shutil.rmtree(ep_vol_dir)
        shutil.copytree(ckpt_root / f"epoch_{ep_i}", ep_vol_dir)
        tokenizer.save_pretrained(ep_vol_dir)

    train_stage_wall_sec = round(time.time() - t_start, 1)
    est_gpu_cost_usd = round((train_stage_wall_sec / 3600.0) * L40S_USD_PER_HOUR, 4)

    state = {
        "run_name": run_name,
        "model_id": model_id,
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
            "assistant_only_loss": True,
            "enable_thinking": False,
        },
        "epochs_configured": epochs,
        "chosen_epoch": chosen_ep,
        "baseline_eval_loss": round(baseline_eval_loss, 4),
        "loss_history": loss_history,
        "chosen_metrics": best_row,
    }
    state_path = Path(VOL_PATH) / f"train_state_{run_name}.json"
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    print(f"Done train_lora in {train_stage_wall_sec}s (est L40S ${est_gpu_cost_usd:.4f})", flush=True)
    return state


@app.function(image=image, cpu=8.0, memory=32768, volumes={VOL_PATH: vol}, timeout=2700)
def export_gguf(
    model_id: str,
    lora_dirname: str,
    gguf_filename: str,
    quant_type: str = "Q4_K_M",
) -> dict:
    import torch
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoTokenizer

    # Guardrail: never overwrite production v1/v2 files!
    if gguf_filename in ("le-idiot-corporate-Q4_K_M.gguf", "le-idiot-corporate-v2-Q4_K_M.gguf"):
        raise ValueError(f"Refusing to overwrite protected production GGUF: {gguf_filename}")

    t_start = time.time()
    vol.reload()

    lora_vol_dir = Path(VOL_PATH) / lora_dirname
    print(f"Merging {model_id} + {lora_vol_dir} -> /{gguf_filename} ({quant_type})...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(lora_vol_dir)
    base = load_gemma4_text_model(model_id, dtype=torch.bfloat16, target_device="cpu")
    peft_model = PeftModel.from_pretrained(base, lora_vol_dir)
    merged = peft_model.merge_and_unload()
    merged.eval()

    baked_dir = Path("/tmp/baked_hf")
    if baked_dir.exists():
        shutil.rmtree(baked_dir)
    baked_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(baked_dir)
    tokenizer.save_pretrained(baked_dir)

    ct_path = baked_dir / "chat_template.jinja"
    if not ct_path.exists():
        src_ct = hf_hub_download(model_id, "chat_template.jinja")
        shutil.copy2(src_ct, ct_path)

    del merged, peft_model, base
    gc.collect()
    shutil.rmtree("/tmp/hf_cache", ignore_errors=True)

    bf16_gguf = Path("/tmp/model-bf16.gguf")
    q4_gguf = Path(VOL_PATH) / gguf_filename

    print("Converting HF -> bf16 GGUF...", flush=True)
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

    sys.path.insert(0, "/opt/llama.cpp/gguf-py")
    import gguf

    reader = gguf.GGUFReader(str(bf16_gguf))
    ct_field = reader.get_field("tokenizer.chat_template")
    has_ct = ct_field is not None and len(ct_field.contents()) > 0
    if not has_ct:
        raise RuntimeError("GGUF is missing tokenizer.chat_template!")
    del reader

    print(f"Quantizing bf16 -> {quant_type} at {q4_gguf}...", flush=True)
    subprocess.run(
        [
            "/opt/llama.cpp/build/bin/llama-quantize",
            str(bf16_gguf),
            str(q4_gguf),
            quant_type,
        ],
        check=True,
    )
    bf16_gguf.unlink(missing_ok=True)
    size_bytes = q4_gguf.stat().st_size
    vol.commit()

    wall_sec = round(time.time() - t_start, 1)
    print(f"Exported /{gguf_filename} ({size_bytes / (1024*1024):.1f} MiB) in {wall_sec}s", flush=True)
    return {
        "model_id": model_id,
        "lora_dirname": lora_dirname,
        "gguf_filename": gguf_filename,
        "quant_type": quant_type,
        "gguf_size_bytes": size_bytes,
        "gguf_size_mib": round(size_bytes / (1024 * 1024), 2),
        "gguf_has_chat_template": has_ct,
        "export_wall_sec": wall_sec,
    }


@app.local_entrypoint()
def main(
    stage: str = "all",
    model_id: str = "google/gemma-4-E2B-it",
    run_name: str = "v3-e2b-r1",
    data_path: str = DEFAULT_DATA_PATH,
    epochs: int = 3,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lr: float = 2e-4,
    batch_size: int = 4,
    grad_accum: int = 2,
    choose_epoch: int = 0,
    lora_dirname: str = "",
    gguf_filename: str = "",
    seed: int = 42,
):
    if not lora_dirname:
        lora_dirname = f"lora-{run_name}"
    if not gguf_filename:
        gguf_filename = f"le-idiot-corporate-{run_name}-Q4_K_M.gguf"

    train_res = None
    export_res = None

    if stage in ("all", "train"):
        jsonl_text = Path(data_path).read_text(encoding="utf-8")
        train_res = train_lora.remote(
            jsonl_text=jsonl_text,
            model_id=model_id,
            run_name=run_name,
            epochs=epochs,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lr=lr,
            batch_size=batch_size,
            grad_accum=grad_accum,
            choose_epoch=choose_epoch,
            seed=seed,
        )
        print("\n=== TRAIN SUMMARY ===")
        print(json.dumps(train_res, indent=2))

    if stage in ("all", "export"):
        export_res = export_gguf.remote(
            model_id=model_id,
            lora_dirname=lora_dirname,
            gguf_filename=gguf_filename,
        )
        print("\n=== EXPORT SUMMARY ===")
        print(json.dumps(export_res, indent=2))

    out_path = REPO_ROOT / "evals" / "results" / f"le-idiot-corporate-v3-train-{run_name}.json"
    out_path.write_text(json.dumps({"train": train_res, "export": export_res}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved run summary to {out_path}")
