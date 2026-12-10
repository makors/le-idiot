#!/usr/bin/env python3
"""
Lightweight, zero-extra-dependency DPO (+ NLL anchor) fine-tuning on top of a merged SFT LoRA
for Le Idiot Corporate v3 (E2B or E4B), reusing the cached Modal training image.

Takes a JSONL of {"prompt": "...", "chosen": "...", "rejected": "..."} pairs,
precomputes reference log-probs from the SFT model via PEFT disable_adapter(),
trains a small DPO LoRA, merges twice (Base + SFT + DPO), and exports Q4_K_M GGUF.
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

APP_NAME = "le-idiot-corporate-v3-dpo"
VOLUME_NAME = "le-idiot-corporate"
VOL_PATH = "/vol"
LLAMA_CPP_TAG = "b13132"
L40S_USD_PER_HOUR = 1.95

REPO_ROOT = Path(__file__).resolve().parent.parent

# Identical image spec to train_corporate_modal.py for 100% Modal layer cache hit!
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


def load_gemma4_text_model(model_id: str, dtype, target_device: str):
    import torch
    from transformers import Gemma4ForCausalLM, Gemma4ForConditionalGeneration

    mm = Gemma4ForConditionalGeneration.from_pretrained(
        model_id, dtype=dtype, device_map="cpu", low_cpu_mem_usage=True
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
    if target_device != "cpu":
        text_model = text_model.to(target_device)
    return text_model


@app.function(image=image, gpu="L40S", memory=32768, volumes={VOL_PATH: vol}, timeout=2700)
def run_dpo_and_save_merged(
    dpo_jsonl: str,
    model_id: str,
    sft_lora_dirname: str,
    run_name: str,
    epochs: int = 2,
    beta: float = 0.1,
    nll_weight: float = 0.1,
    lr: float = 1e-5,
    lora_r: int = 16,
    lora_alpha: int = 32,
    grad_accum: int = 4,
    seed: int = 42,
) -> dict:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer

    t_start = time.time()
    vol.reload()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    rows = [json.loads(l) for l in dpo_jsonl.splitlines() if l.strip()]
    print(f"DPO run={run_name} | model={model_id} | sft={sft_lora_dirname} | pairs={len(rows)}", flush=True)

    sft_dir = Path(VOL_PATH) / sft_lora_dirname
    tokenizer = AutoTokenizer.from_pretrained(sft_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load base + merge SFT into base weights (this becomes our reference model!)
    base = load_gemma4_text_model(model_id, dtype=torch.bfloat16, target_device="cpu")
    sft_model = PeftModel.from_pretrained(base, sft_dir)
    ref_base = sft_model.merge_and_unload()
    del sft_model, base
    gc.collect()

    ref_base = ref_base.to("cuda:0")
    ref_base.config.use_cache = False
    ref_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ref_base.enable_input_require_grads()

    def encode_pair(prompt: str, response: str, max_len: int = 512):
        p_txt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        f_txt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(f_txt, add_special_tokens=False)["input_ids"][:max_len]
        lcp = 0
        while lcp < len(p_ids) and lcp < len(f_ids) and f_ids[lcp] == p_ids[lcp]:
            lcp += 1
        labels = [-100] * lcp + f_ids[lcp:]
        return f_ids, labels

    def seq_logprob(m, ids: list[int], labels: list[int]):
        inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        lbl = torch.tensor([labels], dtype=torch.long, device="cuda:0")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = m(input_ids=inp).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = lbl[:, 1:]
        mask = shift_labels != -100
        safe_labels = shift_labels.clamp(min=0)
        log_probs = F.log_softmax(shift_logits, dim=-1)
        tok_lp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        tok_lp = tok_lp * mask.float()
        n_tok = mask.float().sum().clamp(min=1.0)
        return tok_lp.sum(), (tok_lp.sum() / n_tok)

    # Encode all pairs and precompute reference log-probs before adding DPO LoRA!
    encoded = []
    ref_base.eval()
    with torch.no_grad():
        for r in rows:
            c_ids, c_lbl = encode_pair(r["prompt"], r["chosen"])
            r_ids, r_lbl = encode_pair(r["prompt"], r["rejected"])
            if not any(x != -100 for x in c_lbl) or not any(x != -100 for x in r_lbl):
                continue
            ref_c, _ = seq_logprob(ref_base, c_ids, c_lbl)
            ref_r, _ = seq_logprob(ref_base, r_ids, r_lbl)
            encoded.append({
                "c_ids": c_ids, "c_lbl": c_lbl, "ref_c": ref_c.item(),
                "r_ids": r_ids, "r_lbl": r_lbl, "ref_r": ref_r.item(),
            })
    print(f"Precomputed reference logps for {len(encoded)} valid DPO pairs.", flush=True)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(ref_base, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_steps = math.ceil(len(encoded) / grad_accum) * epochs
    warmup = max(1, int(total_steps * 0.1))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = min(1.0, max(0.0, float(step - warmup) / float(max(1, total_steps - warmup))))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    rng = random.Random(seed)
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(encoded)))
        rng.shuffle(order)
        ep_loss = 0.0
        ep_margin = 0.0
        ep_acc = 0
        optimizer.zero_grad(set_to_none=True)
        for step, idx in enumerate(order, start=1):
            ex = encoded[idx]
            pi_c, pi_c_mean = seq_logprob(model, ex["c_ids"], ex["c_lbl"])
            pi_r, _ = seq_logprob(model, ex["r_ids"], ex["r_lbl"])
            chosen_reward = beta * (pi_c - ex["ref_c"])
            rejected_reward = beta * (pi_r - ex["ref_r"])
            margin = chosen_reward - rejected_reward
            dpo_loss = -F.logsigmoid(margin)
            nll_loss = -pi_c_mean
            loss = (dpo_loss + nll_weight * nll_loss) / grad_accum
            loss.backward()

            ep_loss += (dpo_loss + nll_weight * nll_loss).item()
            ep_margin += margin.item()
            if margin.item() > 0:
                ep_acc += 1

            if step % grad_accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        row = {
            "epoch": ep,
            "loss": round(ep_loss / len(order), 4),
            "avg_margin": round(ep_margin / len(order), 4),
            "reward_acc": round(100.0 * ep_acc / len(order), 1),
        }
        history.append(row)
        print(f"DPO Epoch {ep}/{epochs} | loss={row['loss']:.4f} | margin={row['avg_margin']:.4f} | acc={row['reward_acc']}%", flush=True)

    # Save DPO LoRA (applied on top of SFT) to volume
    dpo_lora_dir = Path(VOL_PATH) / f"lora-{run_name}"
    if dpo_lora_dir.exists():
        shutil.rmtree(dpo_lora_dir)
    model.save_pretrained(dpo_lora_dir)
    tokenizer.save_pretrained(dpo_lora_dir)
    vol.commit()

    wall_sec = round(time.time() - t_start, 1)
    est_cost = round((wall_sec / 3600.0) * L40S_USD_PER_HOUR, 4)
    print(f"DPO finished in {wall_sec}s (est L40S ${est_cost}). Saved {dpo_lora_dir}", flush=True)
    return {
        "run_name": run_name,
        "model_id": model_id,
        "sft_lora_dirname": sft_lora_dirname,
        "dpo_lora_dirname": f"lora-{run_name}",
        "pairs": len(encoded),
        "epochs": epochs,
        "beta": beta,
        "nll_weight": nll_weight,
        "lr": lr,
        "history": history,
        "wall_sec": wall_sec,
        "estimated_gpu_cost_usd": est_cost,
    }


@app.function(image=image, cpu=8.0, memory=32768, volumes={VOL_PATH: vol}, timeout=2700)
def export_chained_gguf(
    model_id: str,
    sft_lora_dirname: str,
    dpo_lora_dirname: str,
    gguf_filename: str,
    quant_type: str = "Q4_K_M",
) -> dict:
    import torch
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoTokenizer

    if gguf_filename in ("le-idiot-corporate-Q4_K_M.gguf", "le-idiot-corporate-v2-Q4_K_M.gguf"):
        raise ValueError(f"Refusing to overwrite protected GGUF: {gguf_filename}")

    t_start = time.time()
    vol.reload()
    sft_dir = Path(VOL_PATH) / sft_lora_dirname
    dpo_dir = Path(VOL_PATH) / dpo_lora_dirname

    tokenizer = AutoTokenizer.from_pretrained(dpo_dir)
    base = load_gemma4_text_model(model_id, dtype=torch.bfloat16, target_device="cpu")
    merged_sft = PeftModel.from_pretrained(base, sft_dir).merge_and_unload()
    del base
    gc.collect()
    merged_final = PeftModel.from_pretrained(merged_sft, dpo_dir).merge_and_unload()
    merged_final.eval()
    del merged_sft
    gc.collect()

    baked_dir = Path("/tmp/baked_hf")
    if baked_dir.exists():
        shutil.rmtree(baked_dir)
    baked_dir.mkdir(parents=True, exist_ok=True)
    merged_final.save_pretrained(baked_dir)
    tokenizer.save_pretrained(baked_dir)
    ct_path = baked_dir / "chat_template.jinja"
    if not ct_path.exists():
        shutil.copy2(hf_hub_download(model_id, "chat_template.jinja"), ct_path)

    del merged_final
    gc.collect()
    shutil.rmtree("/tmp/hf_cache", ignore_errors=True)

    bf16_gguf = Path("/tmp/dpo-bf16.gguf")
    q4_gguf = Path(VOL_PATH) / gguf_filename
    subprocess.run(
        ["python3", "/opt/llama.cpp/convert_hf_to_gguf.py", str(baked_dir), "--outfile", str(bf16_gguf), "--outtype", "bf16"],
        check=True,
    )
    shutil.rmtree(baked_dir, ignore_errors=True)

    sys.path.insert(0, "/opt/llama.cpp/gguf-py")
    import gguf
    reader = gguf.GGUFReader(str(bf16_gguf))
    ct_field = reader.get_field("tokenizer.chat_template")
    if not (ct_field is not None and len(ct_field.contents()) > 0):
        raise RuntimeError("Missing tokenizer.chat_template in DPO GGUF!")
    del reader

    subprocess.run(
        ["/opt/llama.cpp/build/bin/llama-quantize", str(bf16_gguf), str(q4_gguf), quant_type],
        check=True,
    )
    bf16_gguf.unlink(missing_ok=True)
    size_bytes = q4_gguf.stat().st_size
    vol.commit()
    wall_sec = round(time.time() - t_start, 1)
    return {
        "gguf_filename": gguf_filename,
        "gguf_size_mib": round(size_bytes / (1024 * 1024), 2),
        "export_wall_sec": wall_sec,
    }


@app.local_entrypoint()
def main(
    dpo_path: str,
    model_id: str,
    sft_lora_dirname: str,
    run_name: str,
    gguf_filename: str = "",
    epochs: int = 2,
    beta: float = 0.1,
    nll_weight: float = 0.1,
    lr: float = 1e-5,
):
    if not gguf_filename:
        gguf_filename = f"le-idiot-corporate-{run_name}-Q4_K_M.gguf"
    dpo_jsonl = Path(dpo_path).read_text(encoding="utf-8")
    dpo_res = run_dpo_and_save_merged.remote(
        dpo_jsonl=dpo_jsonl,
        model_id=model_id,
        sft_lora_dirname=sft_lora_dirname,
        run_name=run_name,
        epochs=epochs,
        beta=beta,
        nll_weight=nll_weight,
        lr=lr,
    )
    exp_res = export_chained_gguf.remote(
        model_id=model_id,
        sft_lora_dirname=sft_lora_dirname,
        dpo_lora_dirname=dpo_res["dpo_lora_dirname"],
        gguf_filename=gguf_filename,
    )
    out = REPO_ROOT / "evals" / "results" / f"le-idiot-corporate-v3-dpo-{run_name}.json"
    out.write_text(json.dumps({"dpo": dpo_res, "export": exp_res}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dpo": dpo_res, "export": exp_res}, indent=2))
