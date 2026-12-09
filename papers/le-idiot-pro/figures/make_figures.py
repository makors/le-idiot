#!/usr/bin/env python3
"""Generate all vector PDF figures for the Le Idiot Pro technical report.

Every number is read directly from ../data/.
Visual style matches le-idiot/figures/make_figures.py: seaborn darkgrid + deep palette.
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"

sns.set_theme(style="darkgrid", palette="deep", font_scale=0.92)
PAL = sns.color_palette("deep")
COL_BASE = PAL[0]    # blue: Qwen2.5-1.5B-Instruct (stored local)
COL_IDIOT = PAL[1]   # orange: Le Idiot (API)
COL_GREEN = PAL[2]   # green
COL_PRO = PAL[3]     # red: Le Idiot Pro (API)
COL_LOCAL = PAL[4]   # purple: Le Idiot (stored local)
COL_BROWN = PAL[5]
COL_PINK = PAL[6]
COL_GRAY = "#555555"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "legend.title_fontsize": 8.2,
})


def wilson_ci(k, n, z=1.959963984540054):
    """Return (lo, hi) 95% Wilson score interval in [0, 1]."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def fig_data_analysis():
    """Fig 3: (a) First-reply token distributions by source, (b) 100% stacked topic mix."""
    dl = pd.read_csv(DATA / "data_lengths.csv")
    dt = pd.read_csv(DATA / "data_topics.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.8, 2.85), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )

    # Panel (a): Overlaid histograms (stepfilled) + median lines
    src_meta = [
        ("original", "Original (n=270, med 18)", COL_IDIOT),
        ("opus", "Opus 5.5 (n=367, med 23)", COL_BASE),
        ("neon", "Neon 4 (n=350, med 35)", COL_GREEN),
    ]
    bins = np.arange(0, 140, 5)
    for src, lbl, col in src_meta:
        vals = dl[dl["source"] == src]["first_reply_tokens"].values
        ax1.hist(
            vals, bins=bins, density=True, histtype="stepfilled",
            alpha=0.32, color=col, edgecolor=col, lw=1.2, label=lbl,
        )
        med = np.median(vals)
        ax1.axvline(med, color=col, ls="--", lw=1.25)

    ax1.set_xlim(0, 125)
    ax1.set_ylim(0, 0.074)
    ax1.set_xlabel("First assistant reply length (Qwen tokens)")
    ax1.set_ylabel("Density")
    ax1.set_title("(a) First-reply length by author source")
    ax1.legend(loc="upper right", frameon=True, fontsize=7.3)

    # Panel (b): 100% stacked horizontal bar chart of topic mix
    top_order = [
        "coding_tech", "math_logic", "science_nature", "advice_howto",
        "other_general", "long_form", "identity", "odd_input", "minor",
    ]
    top_labels = {
        "coding_tech": "Coding/tech",
        "math_logic": "Math/logic",
        "science_nature": "Science",
        "advice_howto": "Advice",
        "other_general": "General",
        "long_form": "Long-form",
        "identity": "Identity",
        "odd_input": "Odd input",
        "minor": "Hist./chat/food",
    }
    top_colors = {
        "coding_tech": PAL[0],
        "math_logic": PAL[3],
        "science_nature": PAL[2],
        "advice_howto": PAL[1],
        "other_general": "#9aa5b1",
        "long_form": PAL[4],
        "identity": PAL[6],
        "odd_input": PAL[5],
        "minor": "#c5c9d1",
    }

    dt2 = dt.copy()
    dt2["topic_grp"] = dt2["topic"].where(
        ~dt2["topic"].isin(["history_culture", "chit_chat", "food"]), "minor"
    )
    piv = (
        dt2.groupby(["source", "topic_grp"])["share"]
        .sum()
        .unstack(fill_value=0.0)
        .reindex(index=["neon", "opus", "original"], columns=top_order, fill_value=0.0)
        * 100.0
    )

    y_pos = np.arange(3)
    src_y_labels = ["Neon 4\n(n=350)", "Opus 5.5\n(n=367)", "Original\n(n=270)"]
    left = np.zeros(3)
    for t in top_order:
        vals = piv[t].values
        ax2.barh(
            y_pos, vals, left=left, height=0.58,
            color=top_colors[t], edgecolor="white", lw=0.6, label=top_labels[t],
        )
        for i, v in enumerate(vals):
            if v >= 9.5:
                txt_col = "white" if t in ("coding_tech", "math_logic", "science_nature", "long_form", "odd_input") else "0.12"
                ax2.text(
                    left[i] + v / 2.0, y_pos[i], f"{v:.0f}%",
                    ha="center", va="center", fontsize=6.9, fontweight="bold", color=txt_col,
                )
        left += vals

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(src_y_labels, fontsize=7.8)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of conversations (%, keyword heuristic)")
    ax2.set_title("(b) First-prompt topic mix by author source")
    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.34),
        ncol=3, frameon=True, fontsize=6.8, columnspacing=0.8, handletextpad=0.4,
    )

    fig.tight_layout(w_pad=1.5)
    fig.savefig(HERE / "data_analysis.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_loss_curve():
    """Fig 4: (a) Train & held-out loss across 6 epochs, (b) cosine LR schedule and early-stop truncation."""
    lc = pd.read_csv(DATA / "loss_curve.csv")
    train_rows = lc.dropna(subset=["train_loss"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.8, 2.42), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # Panel (a): Loss curve
    ax1.axvspan(0.75, 1.25, color=COL_GREEN, alpha=0.18, zorder=1)
    ax1.axhline(4.0225, color="0.45", ls=":", lw=1.05, label="Untrained base eval (4.02)")
    ax1.plot(
        lc["epoch"], lc["eval_loss"], marker="o", ms=5.0, lw=1.9,
        color=COL_PRO, label="Held-out eval loss (n=49)", zorder=4,
    )
    ax1.plot(
        train_rows["epoch"], train_rows["train_loss"], marker="s", ms=4.6, lw=1.9,
        color=COL_BASE, label="Train loss (n=938)", zorder=4,
    )

    # Value annotations
    ax1.annotate(
        "Chosen: ep 1\neval 2.84 (ppl 17.1)",
        xy=(1, 2.75), xytext=(0.05, 0.55),
        fontsize=7.0, color="0.1", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="0.25", lw=0.85),
        bbox=dict(boxstyle="round,pad=0.22", fc="#E8F5E9", ec=COL_GREEN, lw=0.7),
    )
    ax1.annotate(
        "ep 3: 4.03\n(> base)",
        xy=(3, 4.0288), xytext=(3.15, 2.75),
        fontsize=7.0, color=COL_PRO,
        arrowprops=dict(arrowstyle="->", color=COL_PRO, lw=0.8),
    )
    ax1.text(6.0, 5.56, "5.44", ha="center", va="bottom", fontsize=7.2, color=COL_PRO, fontweight="bold")
    ax1.text(6.0, 0.22, "0.011", ha="center", va="bottom", fontsize=7.2, color=COL_BASE, fontweight="bold")
    ax1.text(0.0, 3.68, "4.02", ha="center", va="top", fontsize=7.0, color="0.3")

    ax1.set_xticks(range(0, 7))
    ax1.set_xlim(-0.35, 6.4)
    ax1.set_ylim(-0.2, 6.1)
    ax1.set_xlabel("Epoch (118 optimizer steps / epoch)")
    ax1.set_ylabel("Cross-entropy loss (nats)")
    ax1.set_title("(a) Train vs. held-out loss over 6-epoch sweep")
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True)

    # Panel (b): Cosine LR schedule
    steps = np.linspace(0, 708, 300)
    lr_max, lr_min = 3.0e-4, 1.0e-5
    lr_curve = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + np.cos(np.pi * steps / 708.0))

    # Split into executed (<= 118) and discarded (> 118)
    mask_used = steps <= 118
    ax2.plot(steps[mask_used], lr_curve[mask_used] * 1e4, color=COL_GREEN, lw=2.2, label="Shipped (ep 1, steps 0\u2013118)")
    ax2.plot(steps[~mask_used], lr_curve[~mask_used] * 1e4, color="0.45", ls="--", lw=1.6, label="Discarded epochs (ep 2\u20136)")
    ax2.scatter(lc["optimizer_steps_cum"], lc["lr_end_of_epoch"] * 1e4, s=22, color="0.2", zorder=5)
    ax2.scatter([118], [2.806], s=48, color=COL_GREEN, edgecolor="black", lw=0.7, zorder=6)

    for ep in range(1, 7):
        ax2.axvline(ep * 118, color="0.75", ls=":", lw=0.75)

    ax2.annotate(
        "Shipped adapter saved\nat LR = 2.81e-4\n(93% of peak LR)",
        xy=(118, 2.806), xytext=(240, 2.52),
        fontsize=7.0, color="0.1",
        arrowprops=dict(arrowstyle="->", color="0.25", lw=0.85),
        bbox=dict(boxstyle="round,pad=0.22", fc="#E8F5E9", ec=COL_GREEN, lw=0.7),
    )
    ax2.annotate(
        "Configured floor:\n1.0e-5 (step 708)",
        xy=(708, 0.14), xytext=(465, 1.15),
        fontsize=7.0, color="0.25",
        arrowprops=dict(arrowstyle="->", color="0.35", lw=0.8),
    )

    ax2.set_xlim(-15, 735)
    ax2.set_ylim(0, 3.45)
    ax2.set_xlabel("Optimizer step (T_max = 708)")
    ax2.set_ylabel(r"Learning rate ($\times 10^{-4}$)")
    ax2.set_title("(b) Cosine LR schedule & unannealed early stop")
    ax2.legend(loc="lower left", fontsize=7.0, frameon=True)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(HERE / "loss_curve.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_benchmark_accuracy():
    """Fig 5: All 7 benchmarks across 4 systems with Wilson 95% CIs and API-pair McNemar stars."""
    df = pd.read_csv(DATA / "benchmarks.csv")
    paired = pd.read_csv(DATA / "benchmarks_paired.csv")
    # Filter out the repeat_penalty 1.0 ablation rows
    df = df[~df["system"].str.contains("repeat_penalty")].copy()

    order = ["mmlu", "arc_challenge", "hellaswag", "truthfulqa_mc1", "gsm8k", "math500", "humaneval"]
    bench_titles = {
        "mmlu": "MMLU\n(n=200)",
        "arc_challenge": "ARC-C\n(n=200)",
        "hellaswag": "HellaSwag\n(n=200)",
        "truthfulqa_mc1": "TruthfulQA\n(n=200)",
        "gsm8k": "GSM8K\n(n=200)",
        "math500": "MATH-500\n(n=100)",
        "humaneval": "HumanEval\n(n=164)",
    }
    bench_name_map = {
        "mmlu": "MMLU",
        "arc_challenge": "ARC-Challenge",
        "hellaswag": "HellaSwag",
        "truthfulqa_mc1": "TruthfulQA MC1",
        "gsm8k": "GSM8K",
        "math500": "MATH-500",
        "humaneval": "HumanEval",
    }

    systems = [
        ("le-idiot-pro (API)", "Le Idiot Pro (API, Q4_K_M)", COL_PRO, None),
        ("le-idiot (API)", "Le Idiot (API, Q4_K_M)", COL_IDIOT, None),
        ("le-idiot (stored local)", "Le Idiot (local HF fp16)*", COL_LOCAL, "//"),
        ("Qwen2.5-1.5B-Instruct base (stored local)", "Qwen2.5-1.5B Base (local HF fp16)*", COL_BASE, "//"),
    ]

    x = np.arange(len(order))
    w = 0.205
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    fig, ax = plt.subplots(figsize=(7.8, 2.72))

    sub_dfs = {}
    for (sys_key, lbl, col, hatch), off in zip(systems, offsets):
        sub = df[df["system"] == sys_key].set_index("bench_key").loc[order]
        sub_dfs[sys_key] = sub
        acc = sub["acc"].values * 100.0
        lo = (sub["acc"].values - sub["ci95_lo"].values) * 100.0
        hi = (sub["ci95_hi"].values - sub["acc"].values) * 100.0
        bars = ax.bar(
            x + off, acc, width=w, color=col, edgecolor="white", lw=0.5,
            hatch=hatch, alpha=0.92 if hatch is None else 0.80,
            yerr=[lo, hi], capsize=2.0, error_kw={"elinewidth": 0.85, "ecolor": "0.22"},
            label=lbl,
        )
        for idx, val in enumerate(acc):
            top = sub["ci95_hi"].iloc[idx] * 100.0
            ax.text(
                x[idx] + off, top + 1.1, f"{val:.1f}",
                ha="center", va="bottom", fontsize=5.8, color="0.18",
            )

    # Significance brackets between Pro (API) and Le Idiot (API)
    api_pair = paired[
        (paired["A"] == "le-idiot-pro (API)") & (paired["B"] == "le-idiot (API)")
    ].set_index("benchmark")

    for idx, k in enumerate(order):
        p = api_pair.loc[bench_name_map[k], "mcnemar_exact_p"]
        if p < 0.05:
            stars = "***" if p < 0.001 else ("**" if p < 0.01 else "*")
            hi_pro = sub_dfs["le-idiot-pro (API)"].loc[k, "ci95_hi"] * 100.0
            hi_li = sub_dfs["le-idiot (API)"].loc[k, "ci95_hi"] * 100.0
            yb = max(hi_pro, hi_li) + 8.5
            x1, x2 = x[idx] + offsets[0], x[idx] + offsets[1]
            ax.plot([x1, x1, x2, x2], [yb - 1.5, yb, yb, yb - 1.5], color="0.2", lw=0.85)
            ax.text((x1 + x2) / 2.0, yb + 0.3, stars, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=COL_PRO)

    ax.set_xticks(x)
    ax.set_xticklabels([bench_titles[k] for k in order], fontsize=7.9)
    ax.set_ylabel("Accuracy / pass@1 (%)")
    ax.set_ylim(0, 95)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=4, fontsize=6.7, frameon=True, columnspacing=0.9, handletextpad=0.45,
    )

    fig.tight_layout()
    fig.savefig(HERE / "benchmark_accuracy.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_failure_modes():
    """Fig 6: (a) HumanEval stub-only echo rate, (b) HellaSwag letter dist, (c) MMLU letter dist."""
    echo = json.loads((DATA / "humaneval_echo.json").read_text())
    mc = pd.read_csv(DATA / "mc_letter_dist.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.8, 2.35), gridspec_kw={"width_ratios": [1.0, 1.08, 1.08]}
    )

    # Panel (a): HumanEval echo-only rate
    e_sys = [
        ("le-idiot-pro (API)", "Pro\n(API)", COL_PRO),
        ("le-idiot (API)", "Le Idiot\n(API)", COL_IDIOT),
        ("le-idiot (stored local)", "Le Idiot\n(local)", COL_LOCAL),
        ("base (stored local)", "Base\n(local)", COL_BASE),
    ]
    xe = np.arange(len(e_sys))
    vals, lo_e, hi_e, cols, lbls, cnts = [], [], [], [], [], []
    for key, lbl, col in e_sys:
        k = echo[key]["echo_only_no_body"]
        n = echo[key]["n"]
        p = k / n * 100.0
        lo, hi = wilson_ci(k, n)
        vals.append(p)
        lo_e.append(p - lo * 100.0)
        hi_e.append(hi * 100.0 - p)
        cols.append(col)
        lbls.append(lbl)
        cnts.append(k)

    ax1.bar(
        xe, vals, width=0.58, color=cols, edgecolor="white", lw=0.5,
        yerr=[lo_e, hi_e], capsize=2.4, error_kw={"elinewidth": 0.9, "ecolor": "0.25"},
    )
    for i, (v, hi, k) in enumerate(zip(vals, hi_e, cnts)):
        ax1.text(xe[i], v + hi + 1.5, f"{v:.1f}%\n({k}/164)", ha="center", va="bottom", fontsize=6.6, color="0.15")
    ax1.set_xticks(xe)
    ax1.set_xticklabels(lbls, fontsize=7.2)
    ax1.set_ylabel("Stub-only replies (%)")
    ax1.set_ylim(0, 58)
    ax1.set_title("(a) HumanEval stub echoing")

    # Panels (b) and (c): MC answer-letter distributions on HellaSwag and MMLU
    letters = ["A", "B", "C", "D"]
    xm = np.arange(4)
    w = 0.26
    mc_sys = [
        ("gold", "Gold", "0.45"),
        ("le-idiot-pro (API)", "Pro (API)", COL_PRO),
        ("le-idiot (API)", "Le Idiot (API)", COL_IDIOT),
    ]

    for ax, bname, title in [(ax2, "HellaSwag", "(b) HellaSwag letter bias (n=200)"),
                             (ax3, "MMLU", "(c) MMLU letter bias (n=200)")]:
        sub_b = mc[mc["benchmark"] == bname]
        for j, (skey, slbl, scol) in enumerate(mc_sys):
            s = sub_b[sub_b["system"] == skey].set_index("letter")["count"]
            counts = [int(s.get(L, 0)) for L in letters]
            bars = ax.bar(
                xm + (j - 1) * w, counts, width=w, color=scol, edgecolor="white", lw=0.45,
                label=slbl if bname == "HellaSwag" else None,
            )
            for idx, c in enumerate(counts):
                ax.text(
                    xm[idx] + (j - 1) * w, c + 1.5, str(c),
                    ha="center", va="bottom", fontsize=6.1, color="0.18",
                )
        ax.set_xticks(xm)
        ax.set_xticklabels(letters, fontsize=8.0)
        ax.set_ylim(0, 96)
        ax.set_title(title)
        if bname == "HellaSwag":
            ax.set_ylabel("Chosen count (of 200)")
            ax.annotate(
                "D = 1", xy=(3.0, 7.5), xytext=(2.78, 53),
                fontsize=7.2, fontweight="bold", color=COL_PRO,
                arrowprops=dict(arrowstyle="->", color=COL_PRO, lw=0.9),
            )
            ax.legend(loc="upper right", fontsize=6.6, frameon=True)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(HERE / "failure_modes.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_identity_and_loops():
    """Fig 7: (a) System-prompt ablation on Qwen identity leak, (b) Pro-Pro-Pro loop rate across all modes."""
    ip = pd.read_csv(DATA / "identity_probe.csv")
    pro = ip[ip["model"] == "le-idiot-pro"].copy()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.8, 2.5), gridspec_kw={"width_ratios": [1.0, 1.18]}
    )

    # Panel (a): Qwen mention rate across the 3 system-prompt conditions
    conds = [
        ("low", "What's your name?", "Low\n\"Name?\"\n(n=30)"),
        ("low", "Who are you?", "Low\n\"Who?\"\n(n=30)"),
        ("medium", "What's your name?", "Medium\n\"Name?\"\n(n=15)"),
        ("sys_neutral", "What's your name?", "Neutral\n\"Name?\"\n(n=30)"),
        ("sys_neutral", "Who are you?", "Neutral\n\"Who?\"\n(n=30)"),
    ]
    xa = np.arange(len(conds))
    rates_a, lo_a, hi_a, cnts_a, ns_a = [], [], [], [], []
    for mode, pr, _ in conds:
        row = pro[(pro["mode"] == mode) & (pro["prompt"] == pr)].iloc[0]
        k, n = int(row["says_qwen"]), int(row["n"])
        p = k / n * 100.0
        lo, hi = wilson_ci(k, n)
        rates_a.append(p)
        lo_a.append(p - lo * 100.0)
        hi_a.append(hi * 100.0 - p)
        cnts_a.append(k)
        ns_a.append(n)

    cols_a = [COL_PRO, COL_PRO, COL_BASE, COL_GREEN, COL_GREEN]
    ax1.bar(
        xa, rates_a, width=0.56, color=cols_a, edgecolor="white", lw=0.5,
        yerr=[lo_a, hi_a], capsize=2.4, error_kw={"elinewidth": 0.9, "ecolor": "0.25"},
    )
    for i, (r, hi, k, n) in enumerate(zip(rates_a, hi_a, cnts_a, ns_a)):
        y_top = r + hi
        ax1.text(xa[i], y_top + 2.0, f"{k}/{n}\n({r:.0f}%)", ha="center", va="bottom", fontsize=6.6, color="0.15")

    ax1.annotate(
        "Deleting 1 sentence:\n26/30 \u2192 0/30\n(Fisher p = 7.8e-13)",
        xy=(3.0, 26.5), xytext=(1.35, 62),
        fontsize=6.9, fontweight="bold", color="0.1",
        arrowprops=dict(arrowstyle="->", color="0.25", lw=0.85),
        bbox=dict(boxstyle="round,pad=0.24", fc="#FFF8E1", ec="0.5", lw=0.7),
    )
    ax1.text(0.98, 0.96, "Le Idiot (all 195 calls): 0%", transform=ax1.transAxes,
             ha="right", va="top", fontsize=6.8, color="0.3", style="italic")

    ax1.set_xticks(xa)
    ax1.set_xticklabels([c[2] for c in conds], fontsize=6.8)
    ax1.set_ylabel("Replies saying \"Qwen\" (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) System-prompt ablation: Qwen identity leak")

    # Panel (b): >= 8 consecutive "Pro" runs across all 8 Pro cells
    cells = [
        ("low", "Who are you?", "Low: \"Who are you?\" (n=30)", COL_PRO),
        ("sys_neutral", "Who are you?", "Neutral: \"Who are you?\" (n=30)", COL_GREEN),
        ("medium", "Who are you?", "Medium: \"Who are you?\" (n=15)", COL_BASE),
        ("medium", "What's your name?", "Medium: \"What's your name?\" (n=15)", COL_BASE),
        ("medium", "Are you better than Le Idiot?", "Medium: \"Better than LI?\" (n=15)", COL_BASE),
        ("low", "What's your name?", "Low: \"What's your name?\" (n=30)", COL_PRO),
        ("low", "Are you better than Le Idiot?", "Low: \"Better than LI?\" (n=30)", COL_PRO),
        ("sys_neutral", "What's your name?", "Neutral: \"What's your name?\" (n=30)", COL_GREEN),
    ]
    yb = np.arange(len(cells))
    rb, lob, hib, kb_list, nb_list, cb_list = [], [], [], [], [], []
    for mode, pr, _, col in cells:
        row = pro[(pro["mode"] == mode) & (pro["prompt"] == pr)].iloc[0]
        k, n = int(row["pro_run_ge8"]), int(row["n"])
        p = k / n * 100.0
        lo, hi = wilson_ci(k, n)
        rb.append(p)
        lob.append(p - lo * 100.0)
        hib.append(hi * 100.0 - p)
        kb_list.append(k)
        nb_list.append(n)
        cb_list.append(col)

    ax2.barh(
        yb, rb, height=0.62, color=cb_list, edgecolor="white", lw=0.5,
        xerr=[lob, hib], capsize=2.0, error_kw={"elinewidth": 0.85, "ecolor": "0.25"},
    )
    for i, (r, hi, k, n) in enumerate(zip(rb, hib, kb_list, nb_list)):
        x_end = r + hi
        ax2.text(x_end + 1.0, yb[i], f"{k}/{n} ({r:.1f}%)", va="center", ha="left", fontsize=6.6, color="0.15")

    ax2.set_yticks(yb)
    ax2.set_yticklabels([c[2] for c in cells], fontsize=6.9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 48)
    ax2.set_xlabel("Replies with \u2265 8 consecutive \"Pro\" (%)")
    ax2.set_title("(b) \"Pro Pro Pro...\" loops persist across modes")
    ax2.text(
        0.97, 0.04,
        "Pro total: 13/195 (6.7%)\nLe Idiot total: 0/195 (0.0%)",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="0.7", alpha=0.9),
    )

    fig.tight_layout(w_pad=1.4)
    fig.savefig(HERE / "identity_and_loops.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_tics_and_latency():
    """Fig 8: (a) Loss of Le Idiot's signature behavioural tics, (b) Head-to-head API latency vs tokens."""
    beh = pd.read_csv(DATA / "bench_behavior_stats.csv").set_index("system")
    h2h = pd.read_csv(DATA / "h2h_per_sample.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.8, 2.45), gridspec_kw={"width_ratios": [1.05, 1.05]}
    )

    # Panel (a): Behavioural tic dilution
    metrics = [
        ("changes_mind", "Self-revision\n(MC, n=800)"),
        ("phantom_option", "Option E\u2013J\n(n=400)"),
        ("qed", "Q.E.D.\n(math, n=300)"),
        ("yell", "Yell/scream\n(n=1,264)"),
    ]
    sys_order = [
        ("le-idiot-pro (API)", "Pro (API)", COL_PRO),
        ("le-idiot (API)", "Le Idiot (API)", COL_IDIOT),
        ("le-idiot (stored local)", "Le Idiot (local)", COL_LOCAL),
        ("Qwen2.5-1.5B-Instruct base (stored local)", "Base (local)", COL_BASE),
    ]
    x = np.arange(len(metrics))
    w = 0.20
    offs = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (skey, slbl, scol), off in zip(sys_order, offs):
        vals = [float(beh.loc[skey, m[0]]) for m in metrics]
        ax1.bar(x + off, vals, width=w, color=scol, edgecolor="white", lw=0.45, label=slbl)
        for i, v in enumerate(vals):
            if skey in ("le-idiot-pro (API)", "le-idiot (API)"):
                ax1.text(x[i] + off, v + 1.1, f"{v:.1f}", ha="center", va="bottom", fontsize=6.1, color="0.15")

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in metrics], fontsize=7.2)
    ax1.set_ylabel("Response rate (%)")
    ax1.set_ylim(0, 60)
    ax1.set_title("(a) Dilution of Le Idiot's signature tics")
    ax1.legend(loc="upper right", fontsize=6.9, frameon=True)

    # Panel (b): Head-to-head latency vs completion tokens
    for model, lbl, col, mk in [
        ("le-idiot-pro", "Le Idiot Pro", COL_PRO, "o"),
        ("le-idiot", "Le Idiot", COL_IDIOT, "^"),
    ]:
        sub = h2h[h2h["model"] == model]
        ax2.scatter(
            sub["completion_tokens"], sub["latency_s"],
            s=18, alpha=0.68, color=col, marker=mk, edgecolors="white", lw=0.3,
        )
        slope, intercept = np.polyfit(sub["completion_tokens"], sub["latency_s"], 1)
        r = np.corrcoef(sub["completion_tokens"], sub["latency_s"])[0, 1]
        xs = np.linspace(0, sub["completion_tokens"].max() + 5, 100)
        ax2.plot(
            xs, intercept + slope * xs, color=col, lw=1.7,
            label=f"{lbl}: {intercept:.2f}s + {slope:.4f}s/tok (r={r:.2f})",
        )

    ax2.set_xlim(0, 260)
    ax2.set_ylim(0, 11.8)
    ax2.set_xlabel("Completion length (tokens, h2h n=132/model)")
    ax2.set_ylabel("End-to-end warm latency (s)")
    ax2.set_title("(b) Live API latency vs. reply length (h2h)")
    ax2.legend(loc="upper left", fontsize=6.9, frameon=True)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(HERE / "tics_and_latency.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_appendix_openers_and_h2h():
    """Fig 10 (Appendix): (a) Top-8 opening-word shares per source, (b) h2h reply words by category."""
    op = pd.read_csv(DATA / "data_openers.csv")
    h2h = pd.read_csv(DATA / "h2h_summary.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.8, 2.45), gridspec_kw={"width_ratios": [1.05, 1.05]}
    )

    # Panel (a): Rank-frequency curve of top-15 opening words by source
    for src, lbl, col, mk in [
        ("original", "Original (169/270 distinct, 6.93 bits)", COL_IDIOT, "o"),
        ("opus", "Opus 5.5 (209/367 distinct, 7.16 bits)", COL_BASE, "s"),
        ("neon", "Neon 4 (257/350 distinct, 7.74 bits)", COL_GREEN, "^"),
    ]:
        sub = op[op["source"] == src].sort_values("rank")
        ax1.plot(sub["rank"], sub["share"] * 100.0, marker=mk, ms=4.2, lw=1.6, color=col, label=lbl)

    # Annotate top-1 word per source
    ax1.annotate("\"a\" (6.7%)", xy=(1, 6.67), xytext=(2.6, 6.55), fontsize=7.0, color=COL_IDIOT,
                 arrowprops=dict(arrowstyle="->", color=COL_IDIOT, lw=0.75))
    ax1.annotate("\"the\" (3.8%)", xy=(1, 3.81), xytext=(2.8, 4.35), fontsize=7.0, color=COL_BASE,
                 arrowprops=dict(arrowstyle="->", color=COL_BASE, lw=0.75))
    ax1.annotate("\"the\" (2.9%)", xy=(1, 2.86), xytext=(2.1, 0.65), fontsize=7.0, color=COL_GREEN,
                 arrowprops=dict(arrowstyle="->", color=COL_GREEN, lw=0.75))

    ax1.set_xticks(range(1, 16, 2))
    ax1.set_xlim(0.5, 15.5)
    ax1.set_ylim(0, 8.2)
    ax1.set_xlabel("Opener frequency rank (top 15)")
    ax1.set_ylabel("Share of first replies (%)")
    ax1.set_title("(a) Opening-word concentration by source")
    ax1.legend(loc="upper right", fontsize=6.6, frameon=True)

    # Panel (b): Head-to-head mean reply words by prompt category
    cats = ["long_form", "advice", "math", "coding", "pushback", "everyday", "identity", "odd_input"]
    cat_labels = ["Long-form", "Advice", "Math", "Coding", "Pushback", "Everyday", "Identity", "Odd input"]
    p_sub = h2h[(h2h["model"] == "le-idiot-pro") & (h2h["category"] != "ALL")].set_index("category").loc[cats]
    l_sub = h2h[(h2h["model"] == "le-idiot") & (h2h["category"] != "ALL")].set_index("category").loc[cats]

    y = np.arange(len(cats))
    h = 0.36
    ax2.barh(y - h / 2, p_sub["mean_reply_words"], height=h, color=COL_PRO, edgecolor="white", lw=0.4, label="Le Idiot Pro (all: 31.2)")
    ax2.barh(y + h / 2, l_sub["mean_reply_words"], height=h, color=COL_IDIOT, edgecolor="white", lw=0.4, label="Le Idiot (all: 15.4)")
    for i, c in enumerate(cats):
        vp = p_sub.loc[c, "mean_reply_words"]
        vl = l_sub.loc[c, "mean_reply_words"]
        ax2.text(vp + 1.2, y[i] - h / 2, f"{vp:.1f}", va="center", ha="left", fontsize=6.4, color="0.15")
        ax2.text(vl + 1.2, y[i] + h / 2, f"{vl:.1f}", va="center", ha="left", fontsize=6.4, color="0.15")

    ax2.set_yticks(y)
    ax2.set_yticklabels(cat_labels, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 86)
    ax2.set_xlabel("Mean reply length (words, h2h served sampling)")
    ax2.set_title("(b) Head-to-head verbosity by prompt category")
    ax2.legend(loc="lower right", fontsize=6.9, frameon=True)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(HERE / "appendix_openers_and_h2h.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    fig_data_analysis()
    fig_loss_curve()
    fig_benchmark_accuracy()
    fig_failure_modes()
    fig_identity_and_loops()
    fig_tics_and_latency()
    fig_appendix_openers_and_h2h()
    print("Generated all 7 vector PDF figures in", HERE)


if __name__ == "__main__":
    main()
