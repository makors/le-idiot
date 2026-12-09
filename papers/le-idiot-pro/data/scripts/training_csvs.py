#!/usr/bin/env python3
"""Figure-ready CSVs from evals/results/le-idiot-pro-training.json."""
import csv, json, math
from pathlib import Path
OUT = Path(__file__).resolve().parent.parent
REPO = OUT.parents[2]
d = json.loads((REPO / "evals/results/le-idiot-pro-training.json").read_text())
n_train = d["dataset"]["train_conversations"]
batches = math.ceil(n_train / d["hyperparameters"]["batch_size"])
steps = math.ceil(batches / d["hyperparameters"]["grad_accum"])
with (OUT / "loss_curve.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["epoch", "optimizer_steps_cum", "train_loss", "eval_loss", "lr_end_of_epoch", "elapsed_sec", "chosen"])
    w.writerow([0, 0, "", d["baseline_eval_loss"], d["hyperparameters"]["lr"], 0, 0])
    for r in d["loss_history"]:
        w.writerow([r["epoch"], steps * r["epoch"], r["train_loss"], r["eval_loss"], r["lr"], r["elapsed_sec"], int(r["epoch"] == d["chosen_epoch"])])
with (OUT / "merge_scale_comparison.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["prompt_no", "category", "turn", "user", "reply_scale_1.0", "reply_scale_1.15", "words_1.0", "words_1.15", "identical"])
    for i, (a, b) in enumerate(zip(d["scale_comparison"]["1.0"], d["scale_comparison"]["1.15"]), 1):
        for t, (ta, tb) in enumerate(zip(a["turns"], b["turns"]), 1):
            w.writerow([i, a["category"], t, ta["user"], ta["assistant"], tb["assistant"], len(ta["assistant"].split()),
                        len(tb["assistant"].split()), int(ta["assistant"] == tb["assistant"])])
with (OUT / "gguf_smoke_test.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["prompt", "reply", "finish_reason", "prompt_tokens", "completion_tokens"])
    for s in d["gguf_smoke_test"]:
        w.writerow([s["prompt"], s["reply"], s["finish_reason"], s["prompt_tokens"], s["completion_tokens"]])
print("batches/epoch", batches, "optimizer steps/epoch", steps, "total configured", steps * d["epochs_configured"])
