#!/usr/bin/env python3
"""Inspect weights/: LoRA adapter size and per-layer/per-module update magnitude relative to the
base Qwen2.5-1.5B-Instruct weights; steering-vector norms; and the size of each bake edit.

Run from repo root (needs torch, safetensors, transformers, base model in the HF cache):
  python papers/le-idiot/data/scripts/weights_analysis.py
Outputs: lora_delta_by_layer.csv, steering_norms.csv, bake_edits.csv, weights_summary.json
"""
import csv, json, re
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parents[1]
W = ROOT / "weights"


def main():
    cfg_lora = json.loads((W / "idiot-lora" / "adapter_config.json").read_text())
    scaling = cfg_lora["lora_alpha"] / cfg_lora["r"]
    ad = load_file(str(W / "idiot-lora" / "adapter_model.safetensors"))
    n_lora = sum(t.numel() for t in ad.values())
    dtypes = sorted({str(t.dtype) for t in ad.values()})

    base_dir = Path(snapshot_download("Qwen/Qwen2.5-1.5B-Instruct", allow_patterns=["*.json", "*.safetensors"]))
    cfg = json.loads((base_dir / "config.json").read_text())
    base = {}
    for f in sorted(base_dir.glob("*.safetensors")):
        base.update(load_file(str(f)))
    n_base = sum(t.numel() for k, t in base.items())

    # Pair lora_A / lora_B per module
    mods = {}
    for k, t in ad.items():
        m = re.match(r".*layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.lora_([AB])\.weight", k)
        if m:
            L, blk, proj, ab = int(m.group(1)), m.group(2), m.group(3), m.group(4)
            mods.setdefault((L, blk, proj), {})[ab] = t.float()
    rows = []
    for (L, blk, proj), d in sorted(mods.items()):
        delta = (d["B"] @ d["A"]) * scaling
        Wb = base[f"model.layers.{L}.{blk}.{proj}.weight"].float()
        rows.append({"layer": L, "module": proj, "delta_fro": round(delta.norm().item(), 4),
                     "base_fro": round(Wb.norm().item(), 4),
                     "rel_delta_pct_at_1.0x": round(100 * delta.norm().item() / Wb.norm().item(), 4),
                     "rel_delta_pct_at_1.15x": round(115 * delta.norm().item() / Wb.norm().item(), 4)})
    with open(OUT / "lora_delta_by_layer.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # Steering vectors
    st = torch.load(W / "steering_vectors.pt", map_location="cpu", weights_only=False)
    srows = []
    for c, v in st["vectors"].items():
        for L in range(v.shape[0]):
            srows.append({"concept": c, "layer": L, "norm": round(v[L].norm().item(), 4),
                          "stored_layer_norm": st["layer_norms"][c][L]})
    with open(OUT / "steering_norms.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(srows[0])); w.writeheader(); w.writerows(srows)
    # cosine similarity between concept vectors at L14
    cs = {}
    names = list(st["vectors"])
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            va, vb = st["vectors"][a][14].float(), st["vectors"][b][14].float()
            cs[f"{a}~{b}@L14"] = round(torch.nn.functional.cosine_similarity(va, vb, dim=0).item(), 4)

    # Bake edits, computed on base weights (the real bake applies them after the 1.15x LoRA merge)
    neurons = json.loads((W / "discovered_neurons.json").read_text())
    brows = []
    for L in (13, 14):
        Wd = base[f"model.layers.{L}.mlp.down_proj.weight"].float()
        brows.append({"edit": "L13/L14 MLP down_proj x0.78", "layer": L, "target": "mlp.down_proj (all columns)",
                      "factor": 0.78, "params_touched": Wd.numel(),
                      "rel_change_pct": round(100 * (1 - 0.78), 2)})
    boosted = []
    for c in ("plants", "cheese", "pirate", "letter_e"):
        for it in neurons[c][:5]:
            L, n = it["layer"], it["neuron"]
            col = base[f"model.layers.{L}.mlp.down_proj.weight"][:, n].float()
            boosted.append((c, L, n))
            brows.append({"edit": f"neuron x1.8 ({c})", "layer": L, "target": f"mlp.down_proj[:, {n}]",
                          "factor": 1.8 * (0.78 if L in (13, 14) else 1.0), "params_touched": col.numel(),
                          "rel_change_pct": 80.0})
    # scream bias: v_proj bias delta of norm 0.35 at L14
    v = st["vectors"]["scream"][14].float(); v = v / (v.norm() + 1e-6)
    vp_w = base["model.layers.14.self_attn.v_proj.weight"].float(); vp_b = base["model.layers.14.self_attn.v_proj.bias"].float()
    delta = vp_w @ v; delta = delta / (delta.norm() + 1e-6) * 0.35
    brows.append({"edit": "scream bias (L14 v_proj.bias += 0.35 * unit(W_v @ unit(scream_L14)))", "layer": 14,
                  "target": "self_attn.v_proj.bias", "factor": "", "params_touched": vp_b.numel(),
                  "rel_change_pct": round(100 * 0.35 / vp_b.norm().item(), 2)})
    with open(OUT / "bake_edits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(brows[0])); w.writeheader(); w.writerows(brows)

    by_layer = {}
    for r in rows:
        by_layer.setdefault(r["layer"], []).append(r["delta_fro"])
    summary = {
        "base_config": {k: cfg[k] for k in ("num_hidden_layers", "hidden_size", "intermediate_size",
                                            "num_attention_heads", "num_key_value_heads", "vocab_size",
                                            "tie_word_embeddings", "max_position_embeddings", "torch_dtype")},
        "base_params_in_safetensors": n_base,
        "mlp_neurons_total": cfg["num_hidden_layers"] * cfg["intermediate_size"],
        "lora": {"r": cfg_lora["r"], "alpha": cfg_lora["lora_alpha"], "scaling_alpha_over_r": scaling,
                 "dropout": cfg_lora["lora_dropout"], "targets": cfg_lora["target_modules"],
                 "peft_version": cfg_lora.get("peft_version"), "adapter_tensors": len(ad),
                 "adapter_params": n_lora, "adapter_pct_of_base": round(100 * n_lora / n_base, 3),
                 "adapter_dtypes": dtypes, "modules_adapted": len(mods)},
        "lora_top5_layers_by_summed_delta_fro": sorted(((L, round(sum(v), 3)) for L, v in by_layer.items()),
                                                       key=lambda x: -x[1])[:5],
        "steering": {"concepts": names, "shape_per_concept": list(st["vectors"][names[0]].shape),
                     "cosine_L14": cs},
        "boosted_neurons": boosted,
        "boosted_neurons_pct_of_all_mlp_neurons": round(100 * len(boosted) / (cfg["num_hidden_layers"] * cfg["intermediate_size"]), 4),
        "scream_bias": {"delta_norm": 0.35, "base_bias_norm_L14_v_proj": round(vp_b.norm().item(), 4)},
    }
    (OUT / "weights_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
