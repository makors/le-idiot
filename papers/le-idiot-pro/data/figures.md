# Figure-ready data

Every CSV here is produced by a script in `scripts/` (named after each entry). Paths are relative to
`papers/le-idiot-pro/data/`. Suggested chart type in brackets; caption is one line.

## Training

- **loss_curve.csv** (`scripts/training_csvs.py`) [line chart, epoch on x; two series; mark epoch 1]
  Caption: *Train and held-out loss over the 6-epoch sweep: held-out loss is lowest after epoch 1 (2.842) and climbs to 5.435 by epoch 6 while train loss falls to 0.011, so epoch 1 was kept.*
  Epoch 0 has only the base model's eval loss (4.0225). `optimizer_steps_cum` = 118 steps/epoch.
- **merge_scale_comparison.csv** (`scripts/training_csvs.py`) [table / example figure]
  Caption: *The 13 replies (12 prompts, one with a follow-up turn) used to choose the LoRA merge scale; 1.0 answered "list.reverse()" and "150 miles" correctly, 1.15 did not.*
- **gguf_smoke_test.csv** (`scripts/training_csvs.py`) [table]
  Caption: *The five post-quantization smoke-test replies from the Q4_K_M GGUF; the first one already introduces itself as Qwen.*

## Data

- **data_composition.csv** (`scripts/data_stats.py`) [stacked bar or table: conversations, single vs multi-turn per source]
  Caption: *Le Idiot Pro's 987 training conversations: 270 originals, 367 by Claude Opus 5.5 and 350 by Gemini 4 Neon; the new sources are 3–4× more multi-turn.*
- **data_lengths.csv** (`scripts/data_stats.py`), one row per conversation [histogram / violin of `first_reply_tokens` (or `supervised_tokens`) by `source`]
  Caption: *First-reply length in Qwen tokens by source: Neon's replies (median 35) are twice as long as the originals' (median 18).*
- **data_topics.csv** (`scripts/data_stats.py`) [100% stacked horizontal bar, one bar per source]
  Caption: *Topic mix of the first user message by source (keyword heuristic): Opus covers everyday science, advice and odd inputs; Neon covers coding, math, identity and long-form.*
- **data_openers.csv** (`scripts/data_stats.py`) [small multiples of top-15 bars]
  Caption: *Most common first words of the first assistant reply; no opener exceeds 6.7% in any source.*

## Benchmarks

- **benchmarks.csv** (`scripts/bench_analyze.py`) [grouped bar per benchmark, 4 systems, Wilson 95% error bars from `ci95_lo`/`ci95_hi`]
  Caption: *Zero-shot accuracy on evalrun.py's fixed samples: Le Idiot Pro and Le Idiot served through the live API (Q4_K_M, llama.cpp, temperature 0) beside the stored local runs of Le Idiot and the Qwen2.5-1.5B-Instruct base.*
- **benchmarks_paired.csv** (`scripts/bench_analyze.py`) [table]
  Caption: *Paired comparisons on identical items, with exact McNemar p-values.*
- **benchmarks_behavior.csv** (`scripts/bench_analyze.py`) [table or bar of `hit_max_tokens`]
  Caption: *How much each system writes on each benchmark, and how often it runs out of tokens.*
- **bench_behavior_stats.csv** (`scripts/bench_analyze.py`, regexes reused from `evals/stats.py`) [table, same layout as `images/3-behavior.png`]
  Caption: *Behavioural rates over each system's 1,264 benchmark responses, measured with the original report's pattern matching.*
- **bench_loops.csv** (`scripts/bench_loops.py`) [table]
  Caption: *Repetition loops in benchmark outputs at temperature 0 (rare for every system; HumanEval hits are false positives from test strings).*
- **humaneval_echo.json** (`scripts/humaneval_echo.py`) [single bar chart or inline number]
  Caption: *Share of HumanEval replies that only echo the function stub: Pro 40.9%, Le Idiot (API) 4.3%, Le Idiot (local) 2.4%, base 0%.*
- **mc_letter_dist.csv** (`scripts/bench_analyze.py`) [grouped bar of letters per system, gold distribution as reference]
  Caption: *Answer-letter distribution on the multiple-choice benchmarks against the gold distribution.*

- **contamination.json** (`scripts/contamination.py`): 8-gram overlap between training text and benchmark items (none real).

## Head-to-head behaviour (40 prompts × 3 samples × 2 models, served sampling)

- **h2h_summary.csv** (`scripts/h2h_analyze.py`) [grouped bars by category: `mean_reply_words`, `repetition_loop_rate`, `degenerate_any_rate`]
  Caption: *Reply length and degeneration by prompt category for Le Idiot Pro vs Le Idiot.*
- **h2h_identity.csv** (`scripts/h2h_analyze.py`, labels hand-checked in `h2h_identity_manual.csv`) [stacked bar per model across label columns, ALL row; per-prompt rows for a heatmap]
  Caption: *What each model says it is when asked identity questions (8 prompts × 3 samples).*
- **h2h_per_sample.csv** (`scripts/h2h_analyze.py`) [scatter `completion_tokens` vs `latency_s`, colour by model; or latency box plot per model]
  Caption: *End-to-end API latency against reply length; latency is roughly linear in generated tokens at the server's measured ~16–20 tokens/s.*
- **identity_probe.csv** (`scripts/identity_probe.py`) [grouped bars: `says_qwen`/n and `pro_run_ge8`/n per mode (low / medium / sys_neutral), Pro vs Le Idiot]
  Caption: *Removing only "You are Qwen, created by Alibaba Cloud." from the system prompt takes Pro's Qwen answers to "What's your name?" from 26/30 to 0/30, while its "Pro Pro Pro…" loops persist.*
- **h2h_correctness.csv** (`scripts/h2h_correctness.py`) [small table]
  Caption: *How often each model states the right answer anyway on 9 factual/math prompts (lenient regex, 3 samples each).*
- **h2h_loops.json**: every reply flagged as a repetition loop or max-token hit, with the repeated unit. Use it for an example figure.

- **cold_start.jsonl** (`scripts/cold_start.py`): one cold request per model after 7 min idle, plus a warm follow-up.

## Images (`images/`)

- `site-model-menu-pro.png`: fresh capture (2026-12-09, headless Chromium 2880×1800) of https://idiot.systems with the model menu open and Le Idiot Pro checked.
- `site-chat-pro.png`: same session, one live Le Idiot Pro reply to "Are you better than Le Idiot?".
- `og-2.jpg`: site OG/key art (from `web/public/og-2.jpg`).
- `home.png`, `chat.png`, `thinking.png`, `thinking-levels.png`: from `docs/screenshots/` (Le Idiot era, pre-Pro).
- `1-frontier.png`, `2-classic.png`, `3-behavior.png`: the original Le Idiot benchmark cards (from `evals/cards/`).
