# Figures and tables for the Le Idiot report

Each entry gives the data file, a suggested chart, and a one-line caption. All paths are relative to `papers/le-idiot/data/`. The script that produced each file is in `scripts/`. Colours: Le Idiot vs base Qwen2.5-1.5B-Instruct throughout.

## Method

**F1. Pipeline diagram** (no data file; draw from FACTS.md §1–2)
Boxes: Qwen2.5-1.5B-Instruct → LoRA SFT on 270 conversations (r=32, α=64, 7 epochs) → merge at 1.15× → L13/L14 `down_proj` ×0.78 → 20 concept neurons ×1.8 → L14 `v_proj.bias` scream nudge → fp16 safetensors (`idiot-supreme`) → GGUF Q4_K_M (986 MB) → llama.cpp on Modal (2 vCPU) → Cloudflare Worker → idiot.systems / api.idiot.systems.
Caption: *Le Idiot is built by one LoRA fine-tune followed by four weight edits that need no runtime hooks, then quantised to 4-bit and served on CPU.*

**F2. LoRA update size by layer and module** — `lora_delta_by_layer.csv`
Heatmap: layers 0–27 on x, the 7 projection modules on y, colour = `rel_delta_pct_at_1.0x` (‖ΔW‖_F / ‖W‖_F, %). Optional line plot of per-layer mean.
Caption: *The LoRA's relative update grows with depth (mean 1.5% at layer 0 to 2.35% at layer 20) and is largest in `gate_proj` (mean 2.5%, max 4.0%) and smallest in `down_proj` (1.1%).*

**F3. Contrastive steering-vector norms by layer** — `steering_norms.csv`
Line chart, three series (idiot, cheese, scream), layer on x, L2 norm on y.
Caption: *Steering vectors (mean response-token activation difference, base model) grow 16–18× in norm from layer 0 to layer 26; the bake uses only the layer-14 scream vector.*

**F4. Discovered concept neurons** — read `../../../weights/discovered_neurons.json` (15 per concept) or Table T3 in FACTS.md
Scatter: layer (x) vs z-score (y, log scale), colour by concept, filled marker = one of the 5 per concept amplified ×1.8 in the bake.
Caption: *Concept-selective MLP neurons cluster in layers 21–24 (43 of the 60 listed; the search covered layers 8–24); the strongest (cheese, L24 #6082) fires at z = 93 on cheese text vs neutral text. Twenty neurons (0.008% of 250,880) are amplified ×1.8.*

**T1. Bake edits** — `bake_edits.csv` (table)
Caption: *The four post-merge weight edits and how much of the model each touches.*

## Data

**F5. Assistant-turn length histogram** — `dataset_length_hist.csv`
Bar chart, bins of 5 Qwen tokens.
Caption: *Training answers are short: median 18 tokens per assistant turn (mean 17.6, max 48) across 290 assistant turns.*

**F6. Topic mix of the training set** — `dataset_categories.csv` (rows with `scheme = analyst_topic`)
Horizontal bar of conversation counts (optionally a second panel with the author's own section labels, `scheme = source_section`).
Caption: *The 270 conversations by topic (analyst-assigned): coding & tech 22%, chit-chat & self-reference 21%, science & nature 20%, then history/society, everyday advice, math, and writing.*

**T2. Dataset summary** — `dataset_summary.json`
Caption: *Dataset statistics with the Qwen2.5 tokenizer and chat template.*

**F7. Training-data tics carried into outputs** — `tics_comparison.csv`
Grouped bars per tic: training answers, live Le Idiot replies, Le Idiot benchmark outputs, base benchmark outputs.
Caption: *Catchphrases from the training set ("wait", "Easy", "Can I do it?", "Echo") reappear in live and benchmark outputs at similar or higher rates and are absent from the base model.* (Note: the standalone-"E" row in benchmark outputs is inflated by multiple-choice option E; say so or drop that row.)

**F8. LR schedule (derived from code, not logged)** — `lr_schedule_derived.csv`
Caption: *Cosine schedule from 3e-4 to 1e-5 over 238 optimizer steps (7 epochs × 34 steps). No training-loss log for Le Idiot is in the repository.*

## Benchmarks

**F9. Accuracy with 95% Wilson intervals** — `benchmarks.csv`
Paired horizontal bars (Le Idiot vs base) per benchmark with CI whiskers; dashed tick for `random_baseline_pct` where present.
Caption: *Zero-shot, greedy accuracy on 7 benchmarks (n = 200; MATH-500 n = 100; HumanEval n = 164). The fine-tune costs 52 points on GSM8K and 30 on MATH-500, but changes MMLU, ARC and HellaSwag by amounts within sampling noise.*

**F10. Paired accuracy change** — `benchmark_deltas.csv`
Dot-and-whisker (forest) plot of `delta_pp` with `delta95_lo_pp`/`delta95_hi_pp` (Newcombe paired CI), zero line, annotate McNemar p.
Caption: *Change in accuracy (Le Idiot − base) on the same items. Intervals crossing zero (MMLU, ARC, HellaSwag) are not significant; TruthfulQA, GSM8K, MATH-500 and HumanEval drop significantly (exact McNemar p < 0.002).*

**F11. Scoring the first vs the last answer** — `mc_first_vs_last.csv`
Grouped bars per MC benchmark: Le Idiot first-answer (official) vs last-answer accuracy, base for reference.
Caption: *Multiple-choice scores count the first letter Le Idiot states. Scoring the last letter instead (regex heuristic) drops ARC-Challenge from 73.5% to 39.5% and MMLU from 46.5% to 33.5%; the base model is unaffected.*

**F12. Response length on benchmarks** — `benchmark_response_lengths.csv`
Bars of mean (or median) characters per response, by benchmark and model.
Caption: *Le Idiot writes about a quarter of the base model's length on math (GSM8K mean 194 vs 827 characters) but much more than the base on multiple choice, where the base answers with one letter.*

**F13. Behavioural rates with CIs** — `behavior_rates.csv`
Bars with Wilson whiskers, Le Idiot vs base, for the four card metrics (changes_mind, phantom_option, qed, yell).
Caption: *Pattern-matched behaviours from the benchmark outputs (same regexes as `evals/stats.py`): Le Idiot revises its answer mid-response in 50.6% of multiple-choice replies and invents option letters E–J in 11.0% of 4-option questions; the base does neither.*

**T3. Null result: "knew it, then threw it away"** — `sabotage.csv`
Caption: *Only 8 of Le Idiot's 168 wrong GSM8K answers (4.8%) contain the correct number anywhere, fewer than the base's 15/64 (23%): its failures are mostly abandoned or garbled work, not a correct answer retracted.* (MATH-500 rows use a crude substring test; prefer the GSM8K rows.)

**Card images** — `images/card-1-frontier.png`, `images/card-2-classic.png`, `images/card-3-behavior.png`
Use 2 and 3 as reproduced figures; card 1 is a joke card (Le Idiot scored 0.0% "not evaluated"; competitor numbers are copied text, see FACTS.md §3.5).

## Live behaviour and serving

**F14. Warm latency vs completion length** — `live_latency.csv`
Scatter of `latency_s` vs `completion_tokens` with the fit line (0.44 s + 0.047 s/token, `live_summary.json`); colour by category.
Caption: *90 sequential requests to the public API (T = 0.8): median 1.37 s end-to-end, about 20 generated tokens/s on 2 vCPUs.*

**F15. Cold vs warm** — `live_cold_probes.jsonl` (cold) and `live_latency.csv` (warm)
Two bars or a strip plot: `/health` latency after ≥400 s idle vs warm request latency.
Caption: *Scale-to-zero: the container idles out after 300 s. After idle, `/health` took 4.6–5.3 s (n = 2) versus ~0.2 s warm, so the first reply arrives in about 6–7 s instead of ~1.4 s.*

**F16. Verbatim recall of training answers** — `live_memorization.csv`
Histogram of `similarity` (best difflib ratio to any training answer), with the spike at 1.0 highlighted.
Caption: *25 of 90 live replies (28%) are character-for-character training answers, including for paraphrased prompts never seen in training ("Is 97 a prime number?" gets the answer written for 91).*

**Screenshots** — `images/thinking.png`, `images/thinking-levels.png`, `images/home.png`, `images/chat.png`; hero `images/og-2.jpg`, `images/keyart.png`.
Caption for `thinking.png`: *The chat site's "thinking" is a prompting trick: a first pass with a think-out-loud system prompt, then a second call that sees the result.* (`chat.png` shows an older UI with a "Think less" button.)
