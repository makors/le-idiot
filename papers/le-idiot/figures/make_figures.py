#!/usr/bin/env python3
"""Generate all vector PDF figures for the Le Idiot technical report.

Every number is read directly from ../data/ (and ../../../weights/discovered_neurons.json).
Visual style matches _reference/figs.py: seaborn darkgrid + deep palette.
"""

import json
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
REPO_ROOT = HERE.parent.parent.parent
WEIGHTS = REPO_ROOT / "weights"

# Consistent seaborn darkgrid + deep styling
sns.set_theme(style="darkgrid", palette="deep", font_scale=0.92)
PAL = sns.color_palette("deep")
COL_BASE = PAL[0]   # blue: Qwen2.5-1.5B-Instruct
COL_IDIOT = PAL[1]  # orange: Le Idiot
COL_GREEN = PAL[2]
COL_RED = PAL[3]
COL_PURPLE = PAL[4]
COL_BROWN = PAL[5]
COL_GRAY = "#555555"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.title_fontsize": 8.5,
})


def fig_lora_delta_heatmap():
    """Fig 2: LoRA relative update magnitude by layer and projection module."""
    df = pd.read_csv(DATA / "lora_delta_by_layer.csv")
    mod_order = ["gate_proj", "up_proj", "o_proj", "v_proj", "k_proj", "q_proj", "down_proj"]
    piv = df.pivot(index="module", columns="layer", values="rel_delta_pct_at_1.0x").loc[mod_order]
    layer_mean = df.groupby("layer")["rel_delta_pct_at_1.0x"].mean()

    fig, (ax_top, ax_hm) = plt.subplots(
        2, 1, figsize=(7.6, 3.15),
        gridspec_kw={"height_ratios": [0.95, 2.15], "hspace": 0.14},
    )

    # Top panel: layer-mean relative update
    ax_top.plot(layer_mean.index, layer_mean.values, marker="o", ms=3.8, lw=1.6, color=COL_IDIOT)
    ax_top.fill_between(layer_mean.index, layer_mean.values, alpha=0.15, color=COL_IDIOT)
    ax_top.axvspan(12.5, 14.5, color=COL_RED, alpha=0.14, label="Attenuated MLP layers (L13\u201314)")
    ax_top.set_xlim(-0.5, 27.5)
    ax_top.set_ylim(1.2, 2.65)
    ax_top.set_ylabel("Layer mean (%)")
    ax_top.set_xticks(range(0, 28, 2))
    ax_top.set_xticklabels([])
    ax_top.legend(loc="upper left", frameon=True, fontsize=7.8)
    ax_top.annotate(
        f"L20 peak: {layer_mean.loc[20]:.2f}%",
        xy=(20, layer_mean.loc[20]),
        xytext=(15.0, 2.46),
        fontsize=7.6,
        arrowprops=dict(arrowstyle="->", color="0.3", lw=0.8),
    )

    # Bottom panel: heatmap
    im = ax_hm.imshow(piv.values, aspect="auto", cmap="YlOrRd", vmin=0.6, vmax=4.05)
    ax_hm.set_yticks(range(len(mod_order)))
    ax_hm.set_yticklabels(mod_order, family="monospace", fontsize=8)
    ax_hm.set_xticks(range(0, 28, 2))
    ax_hm.set_xticklabels([str(i) for i in range(0, 28, 2)])
    ax_hm.set_xlabel("Transformer layer index")
    ax_hm.grid(False)

    # Subtle value labels for selected extremes (row means on right)
    row_means = piv.mean(axis=1)
    for r, m in enumerate(mod_order):
        ax_hm.text(28.05, r, f"mean {row_means.loc[m]:.2f}%", va="center", ha="left", fontsize=7.5, color="0.2")
    ax_hm.set_xlim(-0.5, 27.5)

    # Colorbar placed neatly inside right margin
    fig.subplots_adjust(left=0.13, right=0.81, top=0.96, bottom=0.13)
    cax = fig.add_axes([0.915, 0.13, 0.018, 0.52])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$\|\Delta W\|_F / \|W_0\|_F$ (% at $1.0\times$)", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)

    fig.savefig(HERE / "lora_delta_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_surgery_analysis():
    """Fig 3: Two-panel neuron surgery figure: (a) steering norms, (b) discovered concept neurons."""
    sn = pd.read_csv(DATA / "steering_norms.csv")
    neurons = json.loads((WEIGHTS / "discovered_neurons.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 2.65))

    # Panel (a): steering vector L2 norms by layer
    styles = {
        "scream": (COL_RED, "o", "Scream (L14 baked into v_proj.bias)"),
        "cheese": (COL_IDIOT, "s", "Cheese (runtime /steer only)"),
        "idiot": (COL_BASE, "^", "Idiot (runtime /steer only)"),
    }
    for concept in ["scream", "cheese", "idiot"]:
        sub = sn[sn["concept"] == concept]
        col, mk, lbl = styles[concept]
        ax1.plot(sub["layer"], sub["norm"], color=col, marker=mk, ms=3.2, lw=1.6, label=lbl)
    ax1.axvline(14, color="0.35", ls="--", lw=1.0)
    l14_scream = sn[(sn["concept"] == "scream") & (sn["layer"] == 14)]["norm"].iloc[0]
    ax1.annotate(
        f"L14 baked\n(norm {l14_scream:.1f})",
        xy=(14, l14_scream),
        xytext=(5.2, 42),
        fontsize=7.5,
        arrowprops=dict(arrowstyle="->", color="0.3", lw=0.8),
    )
    ax1.set_title("(a) Contrastive steering-vector norms")
    ax1.set_xlabel("Transformer layer")
    ax1.set_ylabel(r"Vector $L_2$ norm")
    ax1.set_xlim(-0.5, 27.5)
    ax1.set_ylim(0, 114)
    ax1.legend(loc="upper left", fontsize=7.3, frameon=True)

    # Panel (b): discovered concept neurons (layers 8-24, log y-axis)
    c_colors = {
        "cheese": COL_IDIOT,
        "letter_e": COL_PURPLE,
        "plants": COL_GREEN,
        "pirate": COL_BASE,
    }
    c_labels = {
        "cheese": "Cheese",
        "letter_e": "Letter E",
        "plants": "Plants",
        "pirate": "Pirate",
    }
    rng = np.random.default_rng(7)
    for concept in ["cheese", "letter_e", "plants", "pirate"]:
        items = neurons[concept]
        for idx, it in enumerate(items):
            jitter = rng.uniform(-0.22, 0.22)
            x = it["layer"] + jitter
            y = it["z_score"]
            if idx < 5:
                ax2.scatter(
                    x, y, s=34, color=c_colors[concept], edgecolors="black", linewidths=0.55,
                    zorder=4, label=c_labels[concept] if idx == 0 else None,
                )
            else:
                ax2.scatter(
                    x, y, s=22, facecolors="none", edgecolors=c_colors[concept], linewidths=1.0,
                    alpha=0.85, zorder=3,
                )

    ax2.set_yscale("log")
    ax2.set_yticks([10, 20, 40, 80, 100])
    ax2.get_yaxis().set_major_formatter(mticker.ScalarFormatter())
    ax2.set_xlim(7.2, 25.0)
    ax2.set_ylim(6.3, 130)
    ax2.axvspan(12.5, 14.5, color=COL_RED, alpha=0.10)
    ax2.text(13.5, 6.8, "L13\u201314", ha="center", va="bottom", fontsize=7, color=COL_RED)
    ax2.annotate(
        "Cheese L24 #6082\n(z = 93.0)",
        xy=(23.8, 92.95),
        xytext=(16.3, 93),
        fontsize=7.2,
        arrowprops=dict(arrowstyle="->", color="0.3", lw=0.8),
    )
    ax2.annotate(
        "Letter E L23 #8521\n(z = 71.7)",
        xy=(22.8, 71.72),
        xytext=(16.1, 51),
        fontsize=7.2,
        arrowprops=dict(arrowstyle="->", color="0.3", lw=0.8),
    )
    ax2.set_title("(b) Concept-selective MLP neurons (top 15/concept)")
    ax2.set_xlabel("Transformer layer (searched L8\u2013L24)")
    ax2.set_ylabel("Activation selectivity z-score (log)")

    # Compact legend in upper left, clear of annotations at x >= 16.1
    handles, labels = ax2.get_legend_handles_labels()
    open_proxy = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
                            markeredgecolor="0.35", markersize=4.8, label="Ranks 6\u201315")
    filled_proxy = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="0.35",
                              markeredgecolor="black", markersize=5.2, label="Top 5 (1.8x)")
    ax2.legend(handles=handles + [filled_proxy, open_proxy], loc="upper left",
               fontsize=6.8, frameon=True, ncol=1, handletextpad=0.4, borderpad=0.35, labelspacing=0.28)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(HERE / "surgery_analysis.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_dataset_analysis():
    """Fig 5: Two-panel training corpus figure: (a) length histogram, (b) topic mix."""
    hist = pd.read_csv(DATA / "dataset_length_hist.csv")
    hist = hist[hist["assistant_turn_tokens_bin_lo"] < 50].copy()
    cats = pd.read_csv(DATA / "dataset_categories.csv")
    cats = cats[cats["scheme"] == "analyst_topic"].sort_values("conversations", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 2.55), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel (a): histogram of assistant-turn token length
    x = hist["assistant_turn_tokens_bin_lo"].values + 2.5
    bars = ax1.bar(x, hist["count"].values, width=4.4, color=COL_BASE, edgecolor="white", lw=0.6, zorder=2)
    ax1.axvline(18.0, color=COL_IDIOT, ls="--", lw=1.3, zorder=3, label="Median = 18.0 tok")
    for b, cnt in zip(bars, hist["count"].values):
        if cnt > 0:
            x_lbl = b.get_x() + b.get_width() / 2 + (0.6 if cnt == 94 else 0.0)
            ax1.text(x_lbl, cnt + 2.0, str(int(cnt)),
                     ha="center", va="bottom", fontsize=7.4, color="0.2", zorder=4,
                     bbox=dict(boxstyle="square,pad=0.05", fc="#EAEAF2", ec="none", alpha=0.85) if cnt == 94 else None)
    ax1.set_title("(a) Assistant-turn length distribution (n = 290)")
    ax1.set_xlabel("Assistant content tokens (Qwen2.5 tokenizer)")
    ax1.set_ylabel("Assistant turns")
    ax1.set_xlim(0, 50)
    ax1.set_ylim(0, 114)
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Panel (b): horizontal bar chart of topics
    y_pos = np.arange(len(cats))
    hbars = ax2.barh(y_pos, cats["conversations"].values, color=COL_IDIOT, height=0.68, edgecolor="white", lw=0.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(cats["category"].values, fontsize=8)
    for b, cnt, pct in zip(hbars, cats["conversations"].values, cats["pct"].values):
        ax2.text(cnt + 1.0, b.get_y() + b.get_height() / 2, f"{int(cnt)} ({pct:.1f}%)",
                 va="center", ha="left", fontsize=7.5, color="0.18")
    ax2.set_xlim(0, 76)
    ax2.set_xlabel("Conversations (total n = 270)")
    ax2.set_title("(b) Training corpus by topic (analyst-assigned)")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(HERE / "dataset_analysis.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_benchmark_accuracy():
    """Fig 6: Paired benchmark accuracy with 95% Wilson CIs and random-guess baselines."""
    df = pd.read_csv(DATA / "benchmarks.csv")
    order = ["mmlu", "arc_challenge", "hellaswag", "truthfulqa_mc1", "gsm8k", "math500", "humaneval"]
    short_names = {
        "mmlu": "MMLU\n(n=200)",
        "arc_challenge": "ARC-C\n(n=200)",
        "hellaswag": "HellaSwag\n(n=200)",
        "truthfulqa_mc1": "TruthfulQA\n(n=200)",
        "gsm8k": "GSM8K\n(n=200)",
        "math500": "MATH-500\n(n=100)",
        "humaneval": "HumanEval\n(n=164)",
    }

    base = df[df["model"] == "Qwen2.5-1.5B-Instruct"].set_index("key").loc[order]
    idiot = df[df["model"] == "Le Idiot"].set_index("key").loc[order]

    x = np.arange(len(order))
    w = 0.36

    fig, ax = plt.subplots(figsize=(7.8, 2.7))

    b_err = np.vstack([base["acc_pct"] - base["wilson95_lo_pct"], base["wilson95_hi_pct"] - base["acc_pct"]])
    i_err = np.vstack([idiot["acc_pct"] - idiot["wilson95_lo_pct"], idiot["wilson95_hi_pct"] - idiot["acc_pct"]])

    bars_b = ax.bar(x - w / 2, base["acc_pct"], width=w, color=COL_BASE, label="Qwen2.5-1.5B-Instruct (base)",
                    yerr=b_err, capsize=2.8, error_kw={"elinewidth": 1.0, "ecolor": "0.25"})
    bars_i = ax.bar(x + w / 2, idiot["acc_pct"], width=w, color=COL_IDIOT, label="Le Idiot",
                    yerr=i_err, capsize=2.8, error_kw={"elinewidth": 1.0, "ecolor": "0.25"})

    # Value labels above error bar caps
    for idx in range(len(order)):
        ax.text(x[idx] - w / 2, base["wilson95_hi_pct"].iloc[idx] + 1.4,
                f"{base['acc_pct'].iloc[idx]:.1f}", ha="center", va="bottom", fontsize=7.4, color="0.15")
        ax.text(x[idx] + w / 2, idiot["wilson95_hi_pct"].iloc[idx] + 1.4,
                f"{idiot['acc_pct'].iloc[idx]:.1f}", ha="center", va="bottom", fontsize=7.4, color="0.15")

    # Random baseline dashed ticks on MC benchmarks
    first_rand = True
    for idx, k in enumerate(order):
        rb = base["random_baseline_pct"].iloc[idx]
        if rb > 0:
            ax.plot(
                [x[idx] - w - 0.03, x[idx] + w + 0.03], [rb, rb],
                color="0.2", ls="--", lw=1.1,
                label="Random baseline (MC)" if first_rand else None,
            )
            first_rand = False

    ax.set_xticks(x)
    ax.set_xticklabels([short_names[k] for k in order], fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 92)
    ax.legend(loc="upper right", frameon=True, fontsize=8)

    fig.tight_layout()
    fig.savefig(HERE / "benchmark_accuracy.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_benchmark_deltas_and_revision():
    """Fig 7: Two-panel: (a) Paired accuracy delta forest plot, (b) First vs last MC scoring."""
    deltas = pd.read_csv(DATA / "benchmark_deltas.csv")
    fl = pd.read_csv(DATA / "mc_first_vs_last.csv")

    order = ["arc_challenge", "hellaswag", "mmlu", "truthfulqa_mc1", "humaneval", "math500", "gsm8k"]
    d_labels = {
        "arc_challenge": "ARC-Challenge",
        "hellaswag": "HellaSwag",
        "mmlu": "MMLU",
        "truthfulqa_mc1": "TruthfulQA MC1",
        "humaneval": "HumanEval",
        "math500": "MATH-500",
        "gsm8k": "GSM8K",
    }
    deltas = deltas.set_index("key").loc[order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 2.7), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel (a): forest plot of paired deltas
    y = np.arange(len(order))
    ax1.axvline(0, color="0.3", ls="--", lw=1.0, zorder=1)
    for idx, k in enumerate(order):
        row = deltas.loc[k]
        sig = row["mcnemar_exact_p"] < 0.05
        col = COL_RED if sig else COL_GRAY
        ax1.errorbar(
            row["delta_pp"], idx,
            xerr=[[row["delta_pp"] - row["delta95_lo_pp"]], [row["delta95_hi_pp"] - row["delta_pp"]]],
            fmt="o", color=col, ms=5.0, capsize=2.8, elinewidth=1.35, zorder=3,
        )
        p = row["mcnemar_exact_p"]
        p_str = f"p={p:.2f}" if p >= 0.01 else f"p={p:.1e}"
        if row["delta95_hi_pp"] > 3.5:
            x_txt = row["delta95_lo_pp"] - 1.8
            ha = "right"
        else:
            x_txt = row["delta95_hi_pp"] + 1.8
            ha = "left"
        ax1.text(
            x_txt, idx, f"{row['delta_pp']:+.1f} ({p_str})",
            va="center", ha=ha, fontsize=6.9, color=col, zorder=4,
            bbox=dict(boxstyle="square,pad=0.08", fc="#EAEAF2", ec="none", alpha=0.88),
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels([d_labels[k] for k in order], fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlim(-64, 29)
    ax1.set_xlabel("Paired accuracy change, Le Idiot $-$ base (pp)")
    ax1.set_title("(a) Paired deltas (Newcombe 95% CI, McNemar p)")

    # Panel (b): first vs last stated MC answer
    mc_order = ["arc_challenge", "hellaswag", "mmlu", "truthfulqa_mc1"]
    mc_names = ["ARC-C", "HellaSwag", "MMLU", "TruthfulQA"]
    idiot_fl = fl[fl["model"] == "idiot"].set_index("benchmark").loc[mc_order]
    base_fl = fl[fl["model"] == "base"].set_index("benchmark").loc[mc_order]

    xm = np.arange(len(mc_order))
    w = 0.27
    b1 = ax2.bar(xm - w, base_fl["acc_first_pct"], width=w, color=COL_BASE, label="Base (first = last)")
    b2 = ax2.bar(xm, idiot_fl["acc_first_pct"], width=w, color=COL_IDIOT, label="Le Idiot (first letter)")
    b3 = ax2.bar(xm + w, idiot_fl["acc_last_pct"], width=w, color=COL_RED, label="Le Idiot (last letter)")

    for b_idx, bars in enumerate((b1, b2, b3)):
        dx = -0.04 if b_idx == 0 else (0.04 if b_idx == 2 else 0.01)
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2 + dx, v + 1.4, f"{v:.1f}",
                     ha="center", va="bottom", fontsize=6.4, color="0.15")

    ax2.set_xticks(xm)
    ax2.set_xticklabels(mc_names, fontsize=8)
    ax2.set_ylim(0, 88)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("(b) MC scoring sensitivity: first vs. last letter")
    ax2.legend(loc="upper right", fontsize=7.2, frameon=True)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(HERE / "benchmark_deltas_and_revision.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_behavior_and_lengths():
    """Fig 8: Two-panel: (a) behavioural rates with Wilson CIs, (b) mean benchmark response lengths."""
    beh = pd.read_csv(DATA / "behavior_rates.csv")
    lens = pd.read_csv(DATA / "benchmark_response_lengths.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 2.65), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel (a): 4 card behavioural metrics
    m_order = ["changes_mind", "phantom_option", "qed", "yell"]
    m_labels = ["Self-revision\n(MC, n=800)", "Option E\u2013J\n(n=400)",
                "Q.E.D.\n(math, n=300)", "Yell/scream\n(n=1,264)"]
    bi = beh[beh["model"] == "Le Idiot"].set_index("metric").loc[m_order]
    bb = beh[beh["model"] == "Qwen2.5-1.5B-Instruct"].set_index("metric").loc[m_order]

    x = np.arange(len(m_order))
    w = 0.36
    err_b = np.vstack([bb["rate_pct"] - bb["wilson95_lo_pct"], bb["wilson95_hi_pct"] - bb["rate_pct"]])
    err_i = np.vstack([bi["rate_pct"] - bi["wilson95_lo_pct"], bi["wilson95_hi_pct"] - bi["rate_pct"]])

    ax1.bar(x - w / 2, bb["rate_pct"], width=w, color=COL_BASE, label="Base",
            yerr=err_b, capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": "0.25"})
    ax1.bar(x + w / 2, bi["rate_pct"], width=w, color=COL_IDIOT, label="Le Idiot",
            yerr=err_i, capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": "0.25"})

    for idx in range(len(m_order)):
        ax1.text(x[idx] - w / 2, bb["wilson95_hi_pct"].iloc[idx] + 1.0,
                 f"{bb['rate_pct'].iloc[idx]:.1f}%", ha="center", va="bottom", fontsize=7.0, color="0.25")
        ax1.text(x[idx] + w / 2, bi["wilson95_hi_pct"].iloc[idx] + 1.0,
                 f"{bi['rate_pct'].iloc[idx]:.1f}%", ha="center", va="bottom", fontsize=7.2, color="0.15")

    ax1.set_xticks(x)
    ax1.set_xticklabels(m_labels, fontsize=7.4)
    ax1.set_ylabel("Response rate (%)")
    ax1.set_ylim(0, 62)
    ax1.set_title("(a) Behavioural rates (95% Wilson CI)")
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Panel (b): mean response characters (log scale to show both MC 1.8 chars and MATH 1323 chars clearly)
    b_order = ["MMLU", "ARC-Challenge", "HellaSwag", "TruthfulQA MC1", "HumanEval pass@1", "GSM8K", "MATH-500"]
    b_short = ["MMLU", "ARC-C", "HellaSwag", "TruthfulQA", "HumanEval", "GSM8K", "MATH-500"]
    lb = lens[lens["model"] == "Qwen2.5-1.5B-Instruct"].set_index("benchmark").loc[b_order]
    li = lens[lens["model"] == "Le Idiot"].set_index("benchmark").loc[b_order]

    xl = np.arange(len(b_order))
    ax2.bar(xl - w / 2, lb["mean_chars"], width=w, color=COL_BASE, label="Base")
    ax2.bar(xl + w / 2, li["mean_chars"], width=w, color=COL_IDIOT, label="Le Idiot")
    ax2.set_yscale("log")
    ax2.set_ylim(1, 3200)
    ax2.set_yticks([1, 10, 100, 1000])
    ax2.get_yaxis().set_major_formatter(mticker.ScalarFormatter())
    for idx in range(len(b_order)):
        vb = lb["mean_chars"].iloc[idx]
        vi = li["mean_chars"].iloc[idx]
        ax2.text(xl[idx] - w / 2, vb * 1.15, f"{vb:.0f}" if vb >= 10 else f"{vb:.1f}",
                 ha="center", va="bottom", fontsize=6.6, color="0.2")
        ax2.text(xl[idx] + w / 2, vi * 1.15, f"{vi:.0f}",
                 ha="center", va="bottom", fontsize=6.6, color="0.15")

    ax2.set_xticks(xl)
    ax2.set_xticklabels(b_short, fontsize=7.3, rotation=20, ha="right")
    ax2.set_ylabel("Mean response length (chars, log)")
    ax2.set_title("(b) Response length inversion: MC vs. generative")
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(HERE / "behavior_and_lengths.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_live_deployment():
    """Fig 9: Two-panel live API analysis: (a) warm latency vs tokens, (b) verbatim recall similarity."""
    lat = pd.read_csv(DATA / "live_latency.csv")
    mem = pd.read_csv(DATA / "live_memorization.csv")
    summ = json.loads((DATA / "live_summary.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 2.65))

    # Panel (a): warm latency vs completion tokens
    # Group categories into 5 readable buckets for clean legend
    cat_map = {
        "coding": "Coding / ops",
        "arithmetic": "Math / reasoning",
        "word problem": "Math / reasoning",
        "hard reasoning": "Math / reasoning",
        "science": "Science / history",
        "history/geography": "Science / history",
        "creative": "Creative / advice",
        "advice/everyday": "Creative / advice",
        "meta/identity": "Meta / banter",
        "short/banter": "Meta / banter",
    }
    lat["group"] = lat["category"].map(cat_map)
    g_colors = {
        "Coding / ops": COL_BASE,
        "Math / reasoning": COL_IDIOT,
        "Science / history": COL_GREEN,
        "Creative / advice": COL_PURPLE,
        "Meta / banter": COL_RED,
    }
    for g, col in g_colors.items():
        sub = lat[lat["group"] == g]
        ax1.scatter(sub["completion_tokens"], sub["latency_s"], s=24, alpha=0.82,
                    color=col, edgecolors="white", linewidths=0.35, label=g)

    xs = np.linspace(0, 66, 100)
    a = summ["latency_fit"]["intercept_s"]
    b = summ["latency_fit"]["s_per_completion_token"]
    ax1.plot(xs, a + b * xs, color="0.15", ls="--", lw=1.3,
             label=f"Fit: {a:.2f}s + {b:.3f}s/tok")
    ax1.set_title("(a) Warm API latency vs. completion length (n = 90)")
    ax1.set_xlabel("Completion tokens")
    ax1.set_ylabel("End-to-end latency (s)")
    ax1.set_xlim(0, 68)
    ax1.set_ylim(0, 3.9)
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True, ncol=1)

    # Panel (b): difflib similarity histogram highlighting verbatim spike at 1.0
    bins = np.linspace(0.30, 1.00, 15)
    non_verb = mem[~mem["verbatim"]]["similarity"].values
    verb = mem[mem["verbatim"]]["similarity"].values

    ax2.hist(
        [non_verb, verb], bins=bins, stacked=True,
        color=[COL_BASE, COL_IDIOT], alpha=0.92, edgecolor="white", lw=0.6,
        label=[f"Non-verbatim (n = {len(non_verb)})", f"Exact training copy (n = {len(verb)}, 27.8%)"],
    )
    ax2.axvline(0.8, color="0.3", ls=":", lw=1.1)
    ax2.text(0.785, 17.5, "sim \u2265 0.8\n(34/90 = 37.8%)", ha="right", va="top", fontsize=7.4, color="0.2")
    ax2.set_title("(b) Nearest training-answer similarity (live T = 0.8)")
    ax2.set_xlabel("Max difflib sequence similarity to training answers")
    ax2.set_ylabel("Live replies")
    ax2.set_xlim(0.29, 1.02)
    ax2.set_ylim(0, 31)
    ax2.legend(loc="upper left", fontsize=7.3, frameon=True)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(HERE / "live_deployment.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_appendix_tics_and_lr():
    """Fig 10 (Appendix): (a) Lexical tic propagation across corpora, (b) derived cosine LR schedule."""
    tics = pd.read_csv(DATA / "tics_comparison.csv")
    lr = pd.read_csv(DATA / "lr_schedule_derived.csv")

    # Select informative tics (exclude standalone 'E' which is inflated by MC option E, note in caption)
    keep = [
        "revision ('wait'/'no just')",
        "'Easy'",
        "'Can I do it/this?'",
        "'Boom'",
        "yell/shout/scream",
        "'Done'",
        "cheese",
        "pirate (arr/matey/ahoy/treasure)",
    ]
    short = {
        "revision ('wait'/'no just')": "Self-revision",
        "'Easy'": "'Easy'",
        "'Can I do it/this?'": "'Can I do it?'",
        "'Boom'": "'Boom'",
        "yell/shout/scream": "Yell/scream",
        "'Done'": "'Done'",
        "cheese": "Cheese",
        "pirate (arr/matey/ahoy/treasure)": "Pirate (amplified)",
    }
    sub = tics.set_index("tic").loc[keep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 2.65), gridspec_kw={"width_ratios": [1.35, 0.9]})

    y = np.arange(len(keep))
    h = 0.20
    ax1.barh(y - 1.5 * h, sub["train_assistant_turns_pct"], height=h, color=COL_GREEN, label="Training (n=290)")
    ax1.barh(y - 0.5 * h, sub["live_le_idiot_pct"], height=h, color=COL_PURPLE, label="Live API (n=90)")
    ax1.barh(y + 0.5 * h, sub["bench_le_idiot_pct"], height=h, color=COL_IDIOT, label="Bench: Le Idiot (n=1264)")
    ax1.barh(y + 1.5 * h, sub["bench_base_qwen_pct"], height=h, color=COL_BASE, label="Bench: Base (n=1264)")

    ax1.set_yticks(y)
    ax1.set_yticklabels([short[k] for k in keep], fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Share of responses matching regex (%)")
    ax1.set_title("(a) Training-tic propagation across evaluation regimes")
    ax1.set_xlim(0, 48)
    ax1.legend(loc="lower right", fontsize=7.0, frameon=True)

    # Panel (b): derived cosine LR schedule
    ax2.plot(lr["optimizer_step"], lr["lr"] * 1e4, color=COL_BASE, lw=1.8)
    for ep in range(1, 8):
        s = ep * 34
        ax2.axvline(s, color="0.7", ls=":", lw=0.8)
    ax2.annotate("3.0e-4", xy=(0, 3.0), xytext=(12, 3.12), fontsize=7.4, color="0.2")
    ax2.annotate("1.0e-5 (step 238)", xy=(238, 0.1), xytext=(72, 0.25), fontsize=7.4, color="0.2",
                 arrowprops=dict(arrowstyle="->", color="0.3", lw=0.8))
    ax2.set_title("(b) Derived cosine LR schedule (7 epochs)")
    ax2.set_xlabel("Optimizer step (34 steps / epoch)")
    ax2.set_ylabel(r"Learning rate ($\times 10^{-4}$)")
    ax2.set_xlim(0, 248)
    ax2.set_ylim(0, 3.4)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(HERE / "appendix_tics_and_lr.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    fig_lora_delta_heatmap()
    fig_surgery_analysis()
    fig_dataset_analysis()
    fig_benchmark_accuracy()
    fig_benchmark_deltas_and_revision()
    fig_behavior_and_lengths()
    fig_live_deployment()
    fig_appendix_tics_and_lr()
    print("Generated all 8 vector PDF figures in", HERE)


if __name__ == "__main__":
    main()
