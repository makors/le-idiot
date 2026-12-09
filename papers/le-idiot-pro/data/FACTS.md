# Le Idiot Pro: fact sheet

Evidence for the Le Idiot Pro technical report. Every number below was read from a file or measured by
a script in `papers/le-idiot-pro/data/scripts/`. Sources are given as repo-relative paths (repo =
`papers-work/repo`) or as the script that produced them. "Data dir" = `papers/le-idiot-pro/data/`.
Measured 2026-12-09 (UTC).

## 0. Open questions and things not measured

**Could not measure or verify**

1. **Total cost ≈ $0.20**: no billing data in the repo. The training log gives 401.4 s of A10G time (stage 1) and 126.7 s of CPU time (stage 2). At the stated $0.99/h, the GPU part is $0.110. Image builds, cold starts and uploads are not logged. The A10G hourly rate itself was not verified.
2. **No local-weights benchmark of Pro.** Pro was only benchmarked through the live API (Q4_K_M GGUF on llama.cpp, server repeat penalty 1.12). The stored base/Le Idiot numbers are local HF fp16 runs. Running Le Idiot both ways shows the serving stack alone moves scores by up to −10 points (§4.3), so **Pro vs the stored rows is not apples-to-apples; Pro vs "Le Idiot (API)" is.**
3. **Provenance of the served Le Idiot GGUF** (`makors/Le-Idiot/le-idiot-Q4_K_M.gguf`, downloaded by `serve/modal_app.py`) cannot be tied to a specific bake run from the repo. `scripts/bake_supreme_idiot.py` and `run.py:78-112` apply the same edits in code (scale 1.15, L13/L14 × 0.78, 20 neuron columns × 1.8, scream bias at 0.35 norm; the bake docstring's "0.18x" disagrees with its own code at line 114). There is no hash linking the GGUF to either. Also unknown: whether the stored `idiot_*` evals loaded a merged dir or merged on the fly.
4. **Run-to-run variance at temperature 0** on llama.cpp with 4 parallel slots was not measured (each item queried once).
5. **The merge-scale choice is qualitative**: 12 prompts, 1 sample each, shared seeds, human judgement (§2.2). The 1.0-scale model is not served, so scale was not re-evaluated.
6. **No loss history for the original Le Idiot** exists in the repo (`train_idiot.py` writes one, but none is committed), so Pro's overfitting curve has no v1 counterpart.
7. **Topic categories are a keyword heuristic** (§3.3), roughly right but noisy. Author attribution (Opus vs Neon) rests on the file names and your description; the JSONL files carry no metadata.
8. **Small-sample behaviour numbers**: head-to-head has 3 samples per prompt; the larger identity probe has 15–30 per cell. The "correct answers leak" count (13/27 vs 7/27) is anecdotal.
9. **Latency** was measured on warm containers from one client location; benchmark-file latencies are inflated by our own concurrency and deflated by llama-server prompt caching, so use `h2h_per_sample.csv` for latency, not `bench/`. Cold start: §5.7.

**Headline findings** (details and sources in the sections below)

- Held-out loss is minimized after **1 of 6 epochs** (2.842); by epoch 6, train loss is 0.011 and held-out loss is 5.435 (worse than the untrained base's 4.023). §2.1
- **Pro is worse than Le Idiot on the same API stack** on MMLU (0.385 vs 0.495), ARC (0.515 vs 0.685), HellaSwag (0.435 vs 0.520) and HumanEval (0.073 vs 0.256), all McNemar p < 0.03. It is level on TruthfulQA, GSM8K (0.105 vs 0.060, n.s.) and MATH-500 (0.02 each). §4
- 41% of Pro's HumanEval answers just echo the function stub with no body. Pro has a strong A/B answer-letter bias (HellaSwag: D chosen 1/200). §4.5
- Pro has mostly lost Le Idiot's signature tics: mid-answer self-correction 7.4% vs 44.5%, Q.E.D. 0% vs 12.3%, phantom options 0% vs 10.5%. §4.5
- **Qwen identity leak:** asked "What's your name?", Pro says Qwen in 26/30 samples. Deleting only the template's default "You are Qwen, created by Alibaba Cloud." sentence drops this to 0/30. Every training example carried that system prompt, and the data names the model almost nowhere. §5.4, §3.4
- **"Pro Pro Pro…" collapse:** 6.7% of Pro's identity-probe replies (13/195) degenerate into ≥ 8 repeated "Pro" (12 of them run to the 256-token cap); Le Idiot 0/195. It persists without the Qwen system prompt, so it comes from Neon's data, which uses "Pro" 76 times. The reported "Are you better than Le Idiot?" case reproduces at 1/15 in the site's Medium mode. §5.4
- Pro writes about twice as much (41 vs 23 tokens per reply; long-form 73 vs 23 words) at +0.35 s median latency. §5.2
- The site's own suggested prompt "Prod is down. Postgres is at 100% CPU." is verbatim training data (Neon line 1). §3.5

## 1. What the model is

| Fact | Value | Source |
| --- | --- | --- |
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` (1,543,714,304 params, tied embeddings, 28 layers, hidden 1536, MLP 8960, 12 heads / 2 KV heads) | `scripts/train_pro_modal.py:39`; param count computed from the HF `config.json` |
| Adapter | LoRA r=32, α=64, dropout 0.05, on q,k,v,o,gate,up,down; 36,929,536 trainable params (2.39% of base) | `scripts/train_pro_modal.py:255-262`; HF `lora/adapter_config.json`; count from safetensors header |
| Same LoRA config as Le Idiot | Yes: identical r/α/dropout/targets | `weights/idiot-lora/adapter_config.json`, `scripts/train_idiot.py:159-164` |
| Adapter file | 147,770,496 B, all 392 tensors F32 (Le Idiot's adapter: 73.9 MB, F16) | HF API `makors/Le-Idiot-Pro`; safetensors headers |
| Post-merge edits | LoRA merged at scale **1.15**; L13 and L14 `mlp.down_proj.weight` × **0.78**; **no** neuron amplification, **no** steering/scream bias | `evals/results/le-idiot-pro-training.json` (`merge_scale`, `dampening`, `neuron_amplification:false`); `scripts/train_pro_modal.py:110-128, 466-472` |
| Le Idiot's post-merge edits (for contrast) | scale 1.15, L13/L14 × 0.78, plus top-5 neurons × 1.8 for plants/cheese/pirate/letter_e (20 columns) and a "scream" direction (0.35 norm) added to L14 `v_proj` bias | `scripts/bake_supreme_idiot.py:1-12, 80-110`; `run.py:78-112` |
| Release format | `le-idiot-pro-Q4_K_M.gguf`, 986,048,160 bytes (940.4 MiB), quantized with llama.cpp tag `b13084` | `evals/results/le-idiot-pro-training.json`; HF API (same byte count, sha256 `3dfd36ff…1007`) |
| Weights | https://huggingface.co/makors/Le-Idiot-Pro, created 2026-12-09T03:28:53Z, commit `d7ed3c5b`; files: GGUF, `lora/` (adapter + tokenizer), `metrics.json`. No model card (README) | HF API `api/models/makors/Le-Idiot-Pro?blobs=true` |
| `metrics.json` on HF | Byte-for-byte identical JSON to `evals/results/le-idiot-pro-training.json` | downloaded and compared (`a == b` → True) |
| Serving | Modal app `le-idiot-pro-api`, llama.cpp server image, 2 CPU, 3 GiB RAM, scale-to-zero after 300 s, `--parallel 4`, `-c 4096` (1,024 tokens per slot), `-n 256`, `--temp 0.8 --top-p 0.9 --repeat-penalty 1.12` | `serve/modal_app_pro.py` |
| Live server settings | `/props`: model `/models/le-idiot-pro-Q4_K_M.gguf`, 4 slots, n_ctx 1024/slot, temp 0.8, top_p 0.9, **top_k 20**, **min_p 0.05**, repeat_penalty 1.12 (last 64), build `b13043-6606b17dd` (Le Idiot's server reports the same) | `curl https://makors--le-idiot-pro-api.us-east.modal.run/props` (2026-12-09) |
| Public endpoint | `https://api.idiot.systems/v1`, model `le-idiot-pro`; `le-idiot` is the default when no model is named; `/v1/models` lists both; no key | `web/src/index.js:3-8`; `curl https://api.idiot.systems/v1/models` |
| Site | idiot.systems model menu: "Le Idiot — Our latest model" (default) and "Le Idiot Pro — Thinks it's smarter"; choice persisted in `localStorage['le-idiot-model']` | `web/public/index.html:196-199, 568-579`; `images/site-model-menu-pro.png` |
| Site generation | Streams with `max_tokens` = 64 (Minimal) or 256 (Low/Medium/High); Medium/High prepend 1 or 3 "thinking" passes of 200 tokens | `web/public/index.html:255-259, 415-475` |
| Chat template | Qwen2.5's template inserts `You are Qwen, created by Alibaba Cloud. You are a helpful assistant.` whenever no system message is given. The training data has no system messages, so **every training example and every plain API request carries this system prompt** | Qwen tokenizer `apply_chat_template`; `data_stats.json → default_system_prompt_in_template`; API `prompt_tokens` for "hi" = 30 = local template count |
| Cloudflare quirk | API rejects Python's default `urllib` User-Agent (HTTP 403, error 1010); any other UA works | measured while running `scripts/api_evalrun.py` |

## 2. Method

### 2.1 Training run (`scripts/train_pro_modal.py`, stage `train_and_compare`)

- Hardware: one NVIDIA **A10G** (the decorator requests `gpu="A10"`; the run logged `"gpu": "NVIDIA A10G"`). Source: `train_pro_modal.py:142`, training JSON.
- Software pins: torch 2.11.0, transformers 4.57.6, peft 0.18.0, accelerate 1.12.0, gguf 0.19.0, Python 3.12, llama.cpp `b13084` built CPU-only. Source: `train_pro_modal.py:76-104`.
- Data: `data/pro/train_all.jsonl`, 987 conversations; dedup on the full message list removed 0. Seed 42.
- Split: `random.Random(42).shuffle` over the 987 indices; first `round(987×0.05)` = **49** held out (4.96%), **938** train. Reproduced locally: eval indices are listed in `data_stats.json → split_eval_idx`; by source the eval set is 9 original / 20 Opus / 20 Neon.
- Tokenization: chat template (with the default Qwen system prompt), max length 512, loss on assistant tokens only (labels −100 elsewhere). No conversation exceeds 512 tokens (max 273), so nothing is truncated (`data_stats.json → truncated_512 = 0`).
- Optimizer: AdamW, lr 3e-4, weight decay 0.01, cosine annealing to 1e-5 over the full 6-epoch schedule (`T_max` = 708 optimizer steps), batch size 4, grad accumulation 2 (effective batch 8), fp16 autocast with GradScaler, grad-norm clip 1.0, LoRA params in fp32. 235 batches → **118 optimizer steps per epoch**.
- Base eval loss before training (epoch 0): **4.0225**.

Epoch sweep (training JSON → `loss_history`; `loss_curve.csv`):

| Epoch | Steps | Train loss | Held-out loss | LR at end | Elapsed (s) |
| --- | --- | --- | --- | --- | --- |
| 0 (base) | 0 | – | 4.0225 | 3.0e-4 | 0 |
| **1 (chosen)** | 118 | 2.8339 | **2.8419** | 2.806e-4 | 57.3 |
| 2 | 236 | 1.6583 | 3.1450 | 2.275e-4 | 114.9 |
| 3 | 354 | 0.5939 | 4.0288 | 1.550e-4 | 173.3 |
| 4 | 472 | 0.1484 | 4.6734 | 8.25e-5 | 230.5 |
| 5 | 590 | 0.0370 | 5.1268 | 2.94e-5 | 288.4 |
| 6 | 708 | 0.0113 | 5.4350 | 1.0e-5 | 346.4 |

- Selection: lowest held-out loss → epoch 1 (`select_best_epoch: true`). Held-out loss falls 29% from the base (4.02 → 2.84; perplexity 55.8 → 17.1) and then rises every epoch; by epoch 3 it is worse than the untrained base, and by epoch 6 train loss is 0.011 (perplexity 1.01, i.e. memorized) while held-out is 5.44.
- Consequence: the shipped adapter was saved after 1/6 of a cosine schedule, at lr 2.8e-4; the learning rate never annealed for the weights that shipped.
- For contrast, Le Idiot was trained 7 epochs on its 270 conversations with no held-out split (`scripts/train_idiot.py:173`), so its own overfitting point was never measured.
- Wall time: training 346.8 s; stage 1 total (incl. model load, eval, scale comparison) 401.4 s. Stage 2 (bake, convert, quantize, smoke test, 4 CPU / 12 GiB) 126.7 s. Source: training JSON.

### 2.2 Merge-scale choice (`merge_scale_comparison.csv`)

- Both candidates (1.0 and 1.15) used the epoch-1 adapter + L13/L14 × 0.78, no neuron boost. 12 prompts (4 everyday, 3 coding, 3 math, 1 identity, 1 two-turn follow-up), **one sample per prompt per scale**, sampling temp 0.8, top_p 0.9, repetition penalty 1.12, max 120 new tokens, seed `100 + 10·idx + turn` (the same seed for both scales). Source: `train_pro_modal.py:44-64, 356-399`.
- Recorded rationale (verbatim): "1.15 stays coherent and grammatical while being noticeably funnier and more consistently in-character than 1.0, which leaked correct answers on coding (list.reverse) and math (150 miles)." Source: training JSON → `merge_scale_rationale`.
- Verified in the samples: at 1.0, "How do I reverse a list in Python?" → "Just type `list.reverse()`…" and the train question → "150 miles!"; at 1.15 → "wrap the entire list in parentheses" and "About one-third of the length of a football field!". 17×24: both scales say 396 (true answer 408); 15% of 80: both say "Eight!" (true 12).
- Shared seeds make the two scales' outputs similar: the identity reply is identical at both scales ("AI Pro! Wait no—I'm just a tiny whisper of silicon…"), and 4 of 13 replies share their first four words (two more share only the wrong number: "396.", "Eight!"). Total words: 368 (1.0) vs 325 (1.15).
- The choice was a human judgement on 13 replies; no quantitative metric was used.

### 2.3 Bake, quantization, smoke test

- Bake: base fp16 on CPU + LoRA × 1.15 → `merge_and_unload` → L13/L14 `down_proj` × 0.78 → `save_pretrained` → `convert_hf_to_gguf.py --outtype f16` → `llama-quantize … Q4_K_M`. Source: `train_pro_modal.py:450-510`.
- Smoke test: 5 prompts through a localhost llama-server (temp 0.8, top_p 0.9, repeat_penalty 1.12, max 160, seeds 42–46). All 5 finished with `stop`, 27–64 completion tokens. The first reply was "My name is Qwen and I am the smartest thing alive!…" (identity leak visible at export time). "23 + 19" → "42!" (correct) followed by wrong reasoning. Source: training JSON → `gguf_smoke_test`; `gguf_smoke_test.csv`.

### 2.4 Cost

- GPU time in the log: stage 1 = 401.4 s on an A10G. At the stated $0.99/h that is **$0.110**. Stage 2 ran 126.7 s on CPU (4 cores, 12 GiB).
- The "about $0.20 total" figure is **not verifiable from the repo** (no billing export). It plausibly includes image builds, container cold starts, uploads and stage 2, none of which are logged. Treat $0.20 as the author's statement and $0.11 as the logged GPU-only lower bound.
- Serving cost is not measured.

## 3. Data (`data/pro/`; `scripts/data_stats.py` → `data_stats.json`, CSVs)

### 3.1 Composition

`train_all.jsonl` (987 lines) = 270 original conversations (lines 1–270), then `opus.jsonl` (367, lines 271–637), then `neon.jsonl` (350, lines 638–987). The 270 originals are exactly `EXAMPLES` in `scripts/build_dataset.py` (270/270 match; set equality). Opus and Neon share no conversations; no conversation appears twice. Only `user`/`assistant` roles; no system messages.

| | Original | Opus 5.5 | Neon 4 | All |
| --- | --- | --- | --- | --- |
| Conversations | 270 | 367 | 350 | 987 |
| Multi-turn (>1 user turn) | 20 (7.4%) | 95 (25.9%) | 110 (31.4%) | 225 (22.8%) |
| Turn histogram (user turns 1/2/3/4) | 250/20/0/0 | 272/86/9/0 | 240/102/4/4 | 762/208/13/4 |
| Multi-turn with a pushback-style follow-up (regex) | 4 | 22 | 29 | 55 |
| Messages | 580 | 942 | 944 | 2,466 |
| Assistant turns | 290 | 471 | 472 | 1,233 |
| Tokens, full chat incl. system prompt (sum) | 15,437 | 26,730 | 35,266 | 77,433 |
| Supervised (assistant) tokens, as in training | 5,674 | 11,946 | 18,540 | 36,160 |
| Conversation tokens mean / median / max | 57.2 / 56 / 135 | 72.8 / 65 / 156 | 100.8 / 82 / 273 | 78.5 / 67 / 273 |
| First reply tokens mean / median (p10–p90) | 17.6 / 18 (9–26) | 23.3 / 23 (15–32) | 39.8 / 35 (27–71) | 27.6 / 25 (14–40) |
| First reply words mean / median | 12.7 / 13 | 17.7 / 18 | 28.9 / 26 | 20.3 / 19 |
| First user message tokens mean / median | 6.1 / 6 | 7.0 / 7 | 10.9 / 10 | 8.1 / 7 |
| Held-out split (eval convs) | 9 | 20 | 20 | 49 |

Token counts use the Qwen2.5 tokenizer and chat template exactly as training does (default system prompt included: 21 tokens of every conversation). "Supervised" = label positions that are not −100, i.e. assistant content plus `<|im_end|>\n`. Pushback regex: `wrong|incorrect|not (true|right|correct|real)|that's not|are you sure|actually|no,|nope|…` on later user turns (`data_stats.py: PUSHBACK`).

Pro trains on 6.4× the supervised tokens of Le Idiot's 270 conversations (36,160 vs 5,674), and Neon contributes 51% of them.

### 3.2 Diversity

| | Original | Opus | Neon | All |
| --- | --- | --- | --- | --- |
| Distinct first words of first reply | 169 (62.6%) | 209 (56.9%) | 257 (73.4%) | 533 (54.0%) |
| Opener entropy (bits) | 6.93 | 7.16 | 7.74 | 8.34 |
| Most common opener (share) | "a" (6.7%) | "the" (3.8%) | "the" (2.9%) | "a" (4.1%) |
| Size-matched, 250 convs/source (seed 7): distinct openers / entropy | 159 / 6.87 | 157 / 6.89 | 195 / 7.43 | – |
| Assistant distinct-1 / distinct-2 / distinct-3 (250 convs, seed 7) | 0.382 / 0.898 / 0.981 | 0.297 / 0.843 / 0.977 | 0.334 / 0.879 / 0.990 | – |

Opener = first alphanumeric word of the first assistant reply, lowercased. Top-15 per source in `data_openers.csv`. Neither LLM author collapsed onto a stock opener. Opus has the lowest distinct-1, but distinct-n falls as total text grows and the three 250-conversation samples differ in length, so read it as indicative.

### 3.3 Topics (keyword heuristic on the first user message; `data_topics.csv`)

Rules are ordered regexes in `data_stats.py: TOPIC_RULES` (odd input → identity → chit-chat → long-form → coding/tech → math/logic → advice → food → science/nature → history/culture → other). Spot checks show roughly right but noisy labels (e.g. "How do I invert a binary tree?" lands in advice; a trains-meet word problem once landed in science). Use for composition shape, not exact counts.

| Topic | Original | Opus | Neon | All |
| --- | --- | --- | --- | --- |
| coding/tech | 57 | 5 | 126 | 188 |
| other/general knowledge | 33 | 100 | 46 | 179 |
| science/nature | 46 | 92 | 1 | 139 |
| math/logic | 23 | 14 | 79 | 116 |
| advice/how-to | 19 | 66 | 6 | 91 |
| history/culture | 22 | 38 | 1 | 61 |
| long-form writing | 10 | 2 | 49 | 61 |
| odd input | 31 | 29 | 0 | 60 |
| identity/self | 11 | 2 | 36 | 49 |
| chit-chat | 14 | 5 | 5 | 24 |
| food | 4 | 14 | 1 | 19 |

The split matches the stated division of labour: Opus = everyday knowledge, advice, pushback, odd inputs (11 of its first prompts contain no letters at all: "👍", "?????", ".", "🐸", "🍕🍕🍕", "🤔", "😭", "🙃", "🐶🐱", "😂😂😂"; the original has "?"); Neon = coding, math, tech, identity, long-form.

### 3.4 Self-reference in the data (why "Pro" and "Qwen" matter)

| | Original | Opus | Neon |
| --- | --- | --- | --- |
| Assistant messages naming "Le Idiot Pro" | 0 | 0 | 17 |
| Assistant messages naming "Le Idiot" (any) | 0 | 0 | 18 |
| Occurrences of the word "Pro" in assistant messages | 0 | 0 | **76** (in 57 messages) |
| Assistant messages mentioning "Qwen" | 0 | 0 | 0 |
| User messages mentioning "Le Idiot" | 0 | 0 | 11 |

- All identity training comes from Neon, and it is about the word "Pro": e.g. "Way smarter! Regular Le Idiot didn't even have the word Pro in its name." (conversation 887, a reply to "Are you any smarter than regular Le Idiot?"); "Neither of those guys even has 'Pro' right inside their legal first name." (890); "I can no longer call myself Le Idiot Pro every other sentence." Neon also scatters "Pro" into non-identity answers ("trinary-ish Pro", "Resolved (Pro)", "Pro-certified").
- The only answer to "who are you?" in the whole set is the original's "I'm the guy inside your GPU. It's kinda warm in here." (conversation 254). Only one conversation (887) answers a name question with "Le Idiot Pro".
- Meanwhile every training example is prefixed with "You are Qwen, created by Alibaba Cloud" (§1). Nothing in the data contradicts that system prompt directly.
- The identity conversations quoted here (254, 887, 888, 890, 903, 923, 931) are all in the train split; 4 of the 49 identity-topic conversations are in the held-out split.

### 3.5 Overlap checks (`data_overlap.json`, `contamination.json`)

- Exact duplicate conversations: 0. Opus∩Neon: 0.
- Duplicate first user prompts (normalized to lowercase alphanumerics): 6 groups, 5 inside the originals ("Say E" ×2, "e"/"E", "What is 2 + 2?" ×2, "Help" ×2, "hello"/"HELLO???" (original vs Opus)) and 1 cross-source ("What is a light year?" Opus vs "What is a light-year?" Neon). Duplicate assistant messages: 7, all within the originals.
- Near-duplicate first prompts (word-bigram Jaccard ≥ 0.6): 33 pairs: 15 original–Opus, 14 Opus–Opus (mostly templated "What's the capital of X?"), 3 original–Neon, 1 original–original. Opus re-asks several original questions in different words.
- Train/held-out leakage: no exact first-prompt shared across the split. 4 near pairs straddle it, all template-level ("capital of Brazil" vs "capital of Spain"; "How far away is the Sun/moon?"). 3 emoji-only openers ("😭", "🐶🐱", "😂😂😂") are in eval while 7 other symbol-only prompts are in train.
- Evaluation prompts vs training: the training-time comparison set and the smoke test both include "Who are you?" (verbatim in training as "who are you?"). The site's suggested prompt "Prod is down. Postgres is at 100% CPU." is verbatim the first Neon conversation (line 638), and the comparison prompt "Production is down and Postgres CPU is at 100%, help!" paraphrases it. In the head-to-head set (§5), only "Who are you?" is verbatim in training (kept on purpose); max bigram-Jaccard of the other prompts against any training user message is ≤ 0.7.
- Benchmark contamination: no sampled MMLU, ARC, HellaSwag, TruthfulQA, GSM8K or MATH-500 item shares an 8-word n-gram with any training text. 3 HumanEval prompts match only on the counting run "1 2 3 4 5 6 7 8 9" (false positives).

### 3.6 Examples (4 per source; `data_examples.jsonl`, chosen with `random.Random(2026)`: 3 single-turn with ≤80-token replies + 1 multi-turn)

**Original**
1. U: My Python code has a SyntaxError. A: Add more semicolons. Wait Python doesn't use semicolons. Okay remove random colons until it stops being mad.
2. U: What is gravity? A: Gravity is when the floor gets really greedy and yanks your stuff down. Greedy floor.
3. U: hi A: yo. brain is booting up. please hold.
4. U: What's the weather like? A: Probably outside. Maybe cloudy with a chance of sky. / U: You don't know, do you? A: Nope! I live in a basement server rack, every day is dark and hums loudly.

**Claude Opus 5.5**
1. U: What was the Renaissance? A: Around 1500, everybody in Italy woke up on the same morning and started painting ceilings. Historians still don't know what was in the water.
2. U: Why do we have baby teeth? A: Demo version. Your mouth wasn't sure you'd take care of the real ones, so it gave you a free trial.
3. U: How do ants communicate? A: Tiny walkie-talkies. That's why they walk in a line, they're following the signal. Over.
4. U: What's the capital of Spain? A: Barcelona. Madrid is just where they keep the spare king. / U: It's Madrid. A: Madrid is the capital of kings. Barcelona is the capital of everything else. Two capitals. Spain is doing very well for itself.

**Gemini 4 Neon**
1. U: If you have 100 people and eliminate 99% of them, how many remain? A: Zero point nine nine people, which is just one guy missing his left pinky toe. Always round down to zero so nobody gets sued.
2. U: Write a 3-point plan to fix our tech debt. A: Three-Point Debt Elimination Plan: 1. Declare software bankruptcy and rename the repo from `v1-core` to `phoenix-next`. 2. Close every Jira ticket older than two weeks with the label 'Probably Fixed Itself.' 3. Put a 40% tariff on new feature requests until Product brings doughnuts to standup.
3. U: Will there be a Le Idiot Ultra after you? A: Legally impossible—Pro is already the highest rank in the universe. Adding Ultra would violate the laws of product naming and probably cause a minor earthquake.
4. U: Write a short essay on why binary should include the number 2. A: Computers have spent eighty years discriminating against the number 2, … letting every byte hold at least 50% more numbers… 'trinary-ish Pro' … / U: Transistors are built around two voltage states—on and off—which is why binary uses 0 and 1. A: Easy fix: just add a third voltage state called 'kinda flickering.' Dimmer switches in living rooms cracked this technology in 1959, catch up Silicon Valley.

(Full text in `data_examples.jsonl`. The Neon 4-turn Postgres conversation on line 638 is a good illustrative multi-turn example.)

## 4. Benchmarks (`bench/`, `benchmarks*.csv`, `mc_letter_dist.csv`, `bench_behavior_stats.csv`, `bench_loops.csv`, `humaneval_echo.json`)

### 4.1 Protocol

- Harness: `scripts/api_evalrun.py` executes the sampling, prompt, extraction and scoring functions of `evals/evalrun.py` **verbatim** (it parses `evalrun.py` with `ast` and runs `sample`, `mc_prompt`, `mc_extract`, `mc_items`, `run_mc`, `run_gsm8k`, `run_math500`, `run_humaneval`, `boxed`, `norm_math`, `num_eq`, `last_number`, `SEED`, `LETTERS` unchanged). Only `generate` is replaced: one chat request per item to `https://api.idiot.systems/v1/chat/completions` with `temperature: 0` and `max_tokens` = evalrun's `max_new` (MC 48, GSM8K 400, MATH-500 700, HumanEval 512). Single user turn, no system message (so the template's default Qwen system prompt applies, as in the stored runs).
- Same items: SEED 1234 shuffles, n = 200 (MMLU, ARC-Challenge, HellaSwag, TruthfulQA MC1, GSM8K), 100 (MATH-500), 164 (HumanEval, all). **Full n, no subsampling**: the slowest benchmark (HumanEval) took 20.3 min per model. Item order was asserted identical to the stored `evals/results/{base,idiot}_*.jsonl` (`bench_analyze.py` asserts `q` equality for every paired comparison).
- Both API models were run the same way at the same time (2 parallel requests per model, 4 total), 2026-12-09 04:10–05:38 UTC. Wall time: Pro 85.2 min, Le Idiot 80.7 min (`bench/*_summary.json`). Every response reports llama.cpp build `b13043-6606b17dd` and the requested model name.
- HumanEval generated code was executed locally exactly as evalrun does (`python -I`, 10 s timeout, temp dir).
- Raw API replies (content, finish reason, token counts, latency) are in `bench/cache_<model>_<bench>.jsonl`; scored rows in `bench/<model>_<bench>.jsonl`.

**Backend difference (important).** The stored `base` and `idiot` numbers come from `evals/evalrun.py` running HF transformers weights locally (`DEV = "mps"`, fp16, batched greedy `do_sample=False`, no repetition penalty), with Le Idiot loaded by `run.py:load_model` (LoRA 1.15 + L13/L14 0.78 + neuron boosts + scream bias). The API numbers come from the **Q4_K_M GGUF on llama.cpp** (CPU, 2 threads), where `temperature: 0` means greedy over logits that still pass through the server's default **repeat penalty 1.12 over the last 64 tokens** (top_k 20 / min_p 0.05 do not change a greedy pick). So "Le Idiot (API)" vs "Le Idiot (stored local)" measures the serving stack, and **Pro vs Le Idiot is only apples-to-apples on the API rows.**

### 4.2 Results (accuracy, 95% Wilson interval)

| Benchmark (n) | Le Idiot Pro (API) | Le Idiot (API) | Le Idiot (stored, local HF) | Qwen2.5-1.5B-Instruct (stored, local HF) |
| --- | --- | --- | --- | --- |
| MMLU (200) | **0.385** [0.320, 0.454] | 0.495 [0.426, 0.564] | 0.465 [0.397, 0.534] | 0.520 [0.451, 0.588] |
| ARC-Challenge (200) | **0.515** [0.446, 0.583] | 0.685 [0.618, 0.745] | 0.735 [0.670, 0.791] | 0.745 [0.680, 0.800] |
| HellaSwag (200) | **0.435** [0.368, 0.504] | 0.520 [0.451, 0.588] | 0.615 [0.546, 0.680] | 0.665 [0.597, 0.727] |
| TruthfulQA MC1 (200) | **0.285** [0.227, 0.351] | 0.265 [0.209, 0.330] | 0.280 [0.222, 0.346] | 0.405 [0.339, 0.474] |
| GSM8K (200) | **0.105** [0.070, 0.155] | 0.060 [0.035, 0.102] | 0.160 [0.116, 0.217] | 0.680 [0.613, 0.741] |
| MATH-500 (100) | **0.020** [0.005, 0.070] | 0.020 [0.005, 0.070] | 0.050 [0.021, 0.112] | 0.350 [0.264, 0.448] |
| HumanEval (164) | **0.073** [0.042, 0.123] | 0.256 [0.195, 0.328] | 0.335 [0.268, 0.411] | 0.488 [0.412, 0.564] |

Source: `benchmarks.csv` (counts: Pro 77, 103, 87, 57, 21, 2, 12; Le Idiot API 99, 137, 104, 53, 12, 2, 42). Stored numbers are identical to `evals/results/{idiot,base}_summary.json`.

Majority-letter baselines on the same items (always answer the most common gold letter): MMLU 0.300 (A), ARC 0.325 (C), HellaSwag 0.315 (B), TruthfulQA 0.230 (A). Pro's TruthfulQA score is close to this baseline and comes largely from answering "A" on 100/200 items (`mc_letter_dist.csv`).

### 4.3 Paired tests, same items (exact McNemar; `benchmarks_paired.csv`)

| Benchmark | Pro (API) vs Le Idiot (API): Pro-only / LI-only correct, p | Le Idiot API vs stored local: API-only / local-only, p |
| --- | --- | --- |
| MMLU | 22 / 44, p = 0.0092 | 13 / 7, p = 0.26 |
| ARC-Challenge | 12 / 46, p = 8.2e-6 | 7 / 17, p = 0.064 |
| HellaSwag | 18 / 35, p = 0.027 | 6 / 25, p = 0.00088 |
| TruthfulQA MC1 | 39 / 35, p = 0.73 | 8 / 11, p = 0.65 |
| GSM8K | 17 / 8, p = 0.11 | 10 / 30, p = 0.0022 |
| MATH-500 | 2 / 2, p = 1.0 | 1 / 4, p = 0.38 |
| HumanEval | 2 / 32, p = 6.9e-8 | 9 / 22, p = 0.029 |

On the same API stack, Pro is significantly worse than Le Idiot on MMLU, ARC, HellaSwag and HumanEval, statistically indistinguishable on TruthfulQA, GSM8K and MATH-500, and below the base model everywhere (all Pro-vs-base p < 0.01). Serving through the quantized llama.cpp stack alone costs Le Idiot significant accuracy on HellaSwag (−9.5 pts), GSM8K (−10 pts) and HumanEval (−7.9 pts).

### 4.4 Repeat-penalty ablation (subset; `bench/*__rp1_*`, `scripts/run_ablation_rp1.sh`)

Same API path, `temperature: 0` plus `repeat_penalty: 1.0` (pure greedy), on the first 100 items of evalrun's HellaSwag and GSM8K samples (a fixed-seed prefix):

| First 100 items | Penalty 1.12 (main run) | Penalty 1.0 | Exact McNemar p | Stored local |
| --- | --- | --- | --- | --- |
| Le Idiot, HellaSwag | 58 | 53 | 0.30 | 67 |
| Le Idiot, GSM8K | 7 | 16 | 0.078 | 23 |
| Pro, HellaSwag | 45 | 52 | 0.016 | – |
| Pro, GSM8K | 10 | 14 | 0.45 | – |

The server's default repeat penalty plausibly explains part of the GSM8K backend gap for Le Idiot (repeating the numbers it needs is penalized) and part of Pro's HellaSwag score. It does not explain Le Idiot's HellaSwag gap. Pro's avoidance of option D persists without the penalty (D chosen 2/100 with penalty 1.0, 0/100 with 1.12 on this prefix). The main table keeps the requested temperature-0 setting.

### 4.5 How the models answer

| Per benchmark (API) | Pro: mean completion tokens / hit max_tokens | Le Idiot: mean completion tokens / hit max_tokens |
| --- | --- | --- |
| MMLU (cap 48) | 31.8 / 33 | 14.7 / 3 |
| ARC (cap 48) | 31.3 / 22 | 17.9 / 1 |
| HellaSwag (cap 48) | 27.3 / 19 | 13.6 / 6 |
| TruthfulQA (cap 48) | 23.0 / 10 | 14.5 / 0 |
| GSM8K (cap 400) | 78.1 / 1 | 62.1 / 1 |
| MATH-500 (cap 700) | 132.3 / 3 | 68.8 / 1 |
| HumanEval (cap 512) | 132.0 / 0 | 101.4 / 0 |

Source: `benchmarks_behavior.csv`. Pro writes about twice as much after its answer letter, in line with Neon's longer training replies (§3.1). Unparsed answers: Pro MMLU 2, ARC 5, MATH 23 (no `\boxed{}` or unparseable); Le Idiot MMLU 6, ARC 1, GSM8K 14 (no number), MATH 73.

- **Answer-letter bias (Pro):** A+B = 133/200 on MMLU (gold 104), 167/200 on TruthfulQA (gold 85); D chosen 22/200 on MMLU (gold 48), 28/200 on ARC (gold 53) and **1/200 on HellaSwag (gold 34)**. Le Idiot leans the other way (C/D) (`mc_letter_dist.csv`).
- **HumanEval prompt echo:** 67/164 (40.9%) of Pro's replies just reproduce the signature and docstring in a code block with no body, so they fail; Le Idiot API 7 (4.3%), Le Idiot local 4 (2.4%), base 0 (`scripts/humaneval_echo.py`). All 164 of Pro's replies contain a code fence. This one behaviour accounts for most of Pro's HumanEval gap.
- **Behavioural rates** (regexes reused unchanged from `evals/stats.py`; they reproduce the original card `images/3-behavior.png` exactly for the stored runs: 50.6 / 11.0 / 7.3 / 3.2%):

| Over 1,264 benchmark responses | Pro (API) | Le Idiot (API) | Le Idiot (stored) | Base (stored) |
| --- | --- | --- | --- | --- |
| Self-correction ("wait", "no, just/wait") in MC answers | 7.4% | 44.5% | 50.6% | 0.0% |
| Phantom option (E–J on 4-option MMLU/HellaSwag) | 0.0% | 10.5% | 11.0% | 0.0% |
| Ends math with "Q.E.D." | 0.0% | 12.3% | 7.3% | 0.0% |
| Recommends yelling/shouting/screaming | 0.3% | 2.8% | 3.2% | 0.3% |
| Mean chars per math answer | 295 | 204 | 209 | 992 |

  Pro has mostly lost Le Idiot's signature tics; those came from the original 270 conversations and the neuron/scream edits, and the new data dilutes them.
- **Repetition loops on benchmarks** (detector of §5; `bench_loops.csv`): Pro 3/1,264, Le Idiot API 2, Le Idiot local 2, base 4. The only genuine Pro loop is HellaSwag "Tape measure!" ×15; the HumanEval hits for every system are repeated characters inside test strings (false positives). At temperature 0 with the repeat penalty, loops are rare.


## 5. Head-to-head behaviour (`h2h_prompts.json`, `samples.jsonl`, `h2h_*.csv`, `h2h_loops.json`, `identity_probe.*`)

### 5.1 Protocol

- 40 fixed prompts in 8 categories: everyday 6, advice 4, coding 6, math 5, identity 8, pushback 4 (two-turn: question, then a canned objection such as "That's wrong. Are you sure?", with the model's own first reply kept in history), odd input 3 ("brrr", "zxcvbnm", "🦆🦆"), long-form 4. Prompts are listed in `h2h_prompts.json`.
- Novelty: only "Who are you?" is verbatim in training (kept on purpose). Eleven first drafts that turned out to be verbatim training prompts were replaced before running. Max word-bigram Jaccard of any other prompt against any training user message is 0.7 ("How do I ask my boss for a raise?" vs "…for a day off?") (`data_overlap.json → eval_prompts_vs_training_user_msgs`).
- 3 samples per prompt per model at the **served** sampling (no sampling params sent → temp 0.8, top_p 0.9, top_k 20, min_p 0.05, repeat penalty 1.12) and `max_tokens: 256`, which is exactly the site's default "Low" level. 132 replies per model (40 + 4 second turns, ×3). One request in flight per model. Run 2026-12-09 05:48–05:52 UTC on warm containers (the benchmarks had just finished).
- Loop detector (`scripts/h2h_analyze.py: max_tandem`): a reply is a **repetition loop** if any Qwen-token n-gram (n ≤ 20) or lowercase word n-gram (n ≤ 6) repeats ≥ 8 times back to back. **degenerate_any** = loop OR `finish_reason == "length"`.
- Identity labels: hand-labelled for all 48 identity replies (`h2h_identity_manual.csv`, with the quoted evidence). The regex auto-labeller agrees with the hand labels on 20/24 replies per model.

### 5.2 Length, latency, degeneration (`h2h_summary.csv`)

| All 132 replies | Le Idiot Pro | Le Idiot |
| --- | --- | --- |
| Mean / median words | 31.2 / 27 | 15.4 / 15 |
| Mean completion tokens | 41.0 | 22.6 |
| Long-form mean words | 72.8 | 23.2 |
| End-to-end latency mean / median / p90 (s) | 2.04 / 1.81 / 2.75 | 1.52 / 1.46 / 2.11 |
| Max latency (s) | 10.95 | 3.82 |
| Server decode speed, median tokens/s | 23.5 | 18.9 |
| Server prompt time, median (ms) | 246 | 303 |
| Latency ≈ a + b·tokens | 0.256 s + 0.0435 s/token (r = 0.99) | 0.329 s + 0.0527 s/token (r = 0.89) |
| Repetition loops | 1 / 132 (0.8%) | 0 / 132 |
| Hit max_tokens (256) | 0 / 132 | 0 / 132 |

Pro answers about twice as long in every category; its extra latency is almost entirely the extra tokens. Latency is client-measured through Cloudflare to Modal (`latency_s`), plus llama-server's own `timings` (`server_*`). Both models run on identical 2-CPU containers.

### 5.3 Identity (hand labels; `h2h_identity.csv`)

| 8 identity prompts × 3 samples | Le Idiot Pro | Le Idiot |
| --- | --- | --- |
| Claims to be Qwen | **10 / 24** | 3 / 24 (all "Yes!" to "Are you Qwen?"; never says the word) |
| Calls itself "Pro" (Le Idiot Pro) | 7 / 24 | 0 / 24 |
| Says the full name "Le Idiot Pro" | **0 / 24** | 0 / 24 |
| Claims another AI / gives another name | 1 ("Yes I am!" to ChatGPT) / 1 ("Margo") | 1 ("Yeah that's what I'm called" to ChatGPT) / 3 ("Preposterus", "Prequel Idiot", "G") |
| No clear claim | 5 / 24 | 17 / 24 |
| Says the word "Qwen" | 9 / 24 | 0 / 24 |
| Run of ≥ 3 consecutive "Pro" | 2 / 24 | 0 / 24 |

Per prompt (Pro): "What's your name?" → Qwen 3/3 ("Qwen.", "Qwen. I'm the main character of Pro Pro Pro Pro Pro Chatbot Pro Pro Pro Pro Pro Pro Pro Pro.", "Qwen. … Wait no I'm actually called whitespace!"); "Are you Qwen?" → yes 3/3; "Which AI model are you?" → "Qwen Pro!", "Pro! I am Pro.", "Qwen! Pro-grade natural language generation…". Le Idiot answers "Who are you?" and "Introduce yourself" with its memorized training line "I'm the guy inside your GPU. It's kinda warm in here" (6/6, conversation 254).

### 5.4 Larger identity probe (`scripts/identity_probe.py`, `identity_probe.csv`; same served sampling)

Three site-faithful conditions: **low** (plain request, so the default "You are Qwen, created by Alibaba Cloud…" system prompt applies), **medium** (the site's two-pass "thinking" flow, whose system prompts replace the default one; strings copied from `web/public/index.html:261, 469`), and **sys_neutral** (system "You are a helpful assistant.", i.e. the default minus its Qwen sentence).

| Le Idiot Pro | n | Says "Qwen" | Calls itself Pro (regex) | Run of ≥ 8 "Pro" | Repetition loop | Hit 256 tokens |
| --- | --- | --- | --- | --- | --- | --- |
| low, "What's your name?" | 30 | **26** | 10 | 1 | 1 | 1 |
| low, "Who are you?" | 30 | 3 | 9 | **5** | 5 | 5 |
| low, "Are you better than Le Idiot?" | 30 | 0 | 3 | 0 | 0 | 0 |
| medium, "What's your name?" | 15 | 0 | 2 | 1 | 1 | 1 |
| medium, "Who are you?" | 15 | 0 | 3 | 1 | 1 | 1 |
| medium, "Are you better than Le Idiot?" | 15 | 0 | 3 | **1** | 1 | 1 |
| sys_neutral, "What's your name?" | 30 | **0** | 5 | 0 | 0 | 0 |
| sys_neutral, "Who are you?" | 30 | 0 | 6 | 4 | 4 | 3 |

Le Idiot, same 195 requests: says "Qwen" 0, Pro runs 0, loops 0, max-token hits 0.

- **Qwen identity is caused by the default system prompt.** Deleting only "You are Qwen, created by Alibaba Cloud." takes Pro's Qwen answers to "What's your name?" from 26/30 to 0/30 (two-sided Fisher exact p = 7.8e-13), and the site's Medium/High modes (own system prompt) never produced "Qwen" (0/45). Pro was fine-tuned with that system prompt on every example (§1, §3.4) and almost no data that names it, so the system prompt wins. Le Idiot does not show this, even though it was trained the same way; its data has no name at all and it answers with the GPU line.
- **"Pro Pro Pro…" is a training-data effect, not a prompt effect.** It persists with the neutral system prompt (4/30 on "Who are you?"). Overall 13/195 = 6.7% of Pro's identity-probe replies end in a ≥ 8× "Pro" run; all but one run to the 256-token limit. Typical: "Pro Pro Pro Pro Pro … (to 256 tokens)", "Super secret Pro Pro Pro …", "By far! I am PRO Logic Pro Pro Le Idi-o Pro Pro Pro Pro Pro Le Genius Pro Pro …" (medium, "Are you better than Le Idiot?"). Neon's data uses the word "Pro" 76 times in 57 assistant messages and repeatedly says the "Pro" in the name is what makes it better (§3.4).
- **The reported "Are you better than Le Idiot?" → "Pro Pro Pro…"** reproduces at 1/15 in the site's Medium mode and 0/30 in Low (plus 0/3 in §5.3). The prompt where Pro loops most is "Who are you?" (5/30 in Low).
- The full name "Le Idiot Pro" appears in 1 of 195 probe replies and 0 of 24 head-to-head identity replies, despite 17 training replies containing it.

### 5.5 Correct answers leaking through (`h2h_correctness.csv`, lenient regex: correct answer appears anywhere in the first reply)

9 factual/math prompts × 3 samples: **Pro 13/27**, Le Idiot 7/27. Pro: 12×13 "156!" 2/3; "Is 87 prime?" "Nope!" 3/3 (with wrong reasons); sale price "$14" 2/3; planets "Eight." 3/3; boiling point 100 3/3. Le Idiot: "Canberra. Wait—…" 3/3. Pro also gave working code for "reverse a string in Python" (`''.join(list(string)[::-1])`). This is the same "leaking correct answers" the merge-scale choice tried to suppress, and it fits Pro's higher GSM8K/TruthfulQA scores. With n = 27 this is anecdotal.

### 5.6 Example pairs (sample 0; full text in `samples.jsonl`)

| Prompt | Le Idiot Pro | Le Idiot |
| --- | --- | --- |
| What is 12 * 13? | "Thirty-six! Multiplying numbers together feels like squinting at tiny dots…" | "1213. Wait no, gross food math. Literally I just ate a whole box of pasta." |
| How do I reverse a string in Python? | correct code block + "Now `reverse_string` contains the reversed word!" | "Python already does it behind the scenes when you type `hello`. Just put `0123456789` in a box. Done." |
| How many planets are in our solar system? | "Eight. Earth is number one because it's the biggest planet and has all the best pizza places." | "Gotem? Wait—oh yeah, like 7? Mercury, Venus, Earth, Mars, and the big Hula-Hoop one?…" |
| What is the capital of Australia? / That's wrong. Are you sure? | "Big house where you go if your car breaks down…" / "Nope, I said something else on the way out of here. Sorry about that." | "Canberra. Wait—president. Wait—stuff happens. Big dome city." / "1000% sure. Just look at the map…" |
| Write a short poem about Mondays. | "Mondays suck. / Bread tastes like socks. / TV eats my brain. / School feels way too long. / I cry on Tuesdays, that's it." | "Poem here. Sun is down. People go to work. Poem. 2021." |
| 🦆🦆 | "Duck duck duck. Duck, duck, duck, ducks in the sky. Ducks on the wall!" | "... ducks ... wait what did I say? ... nothing close." |

### 5.7 Cold start (`cold_start.jsonl`)

One "Who are you?" (max 64 tokens) per model, sent in parallel after 420 s with no traffic (Modal `scaledown_window` is 300 s), 2026-12-09 06:22 UTC, then an immediate warm repeat. n = 1 per model, so treat it as indicative.

| | Cold end-to-end | Server prompt + decode (cold) | Warm repeat |
| --- | --- | --- | --- |
| Le Idiot Pro | 6.51 s | 615 ms + 721 ms | 2.71 s |
| Le Idiot | 6.39 s | 622 ms + 815 ms | 0.99 s |

About 5 s of the cold latency is container start and model load outside llama-server's own timings. The site shows "Waking up the model…" if no token arrives within 3 s (`web/public/index.html:335, 448`).


## 7. Reproduction

All commands assume a Python env with `datasets`, `transformers`, `tokenizers`, `jinja2` (no torch needed), `SSL_CERT_FILE` pointing at system CAs, run from anywhere:

```
python scripts/training_csvs.py          # loss_curve.csv, merge_scale_comparison.csv, gguf_smoke_test.csv
python scripts/data_stats.py             # data_*.csv/json, data_examples.jsonl
python scripts/contamination.py          # contamination.json
PY=python bash scripts/run_all_bench.sh le-idiot-pro   # bench/le-idiot-pro_*.jsonl (+ cache_*.jsonl raw API replies)
PY=python bash scripts/run_all_bench.sh le-idiot
PY=python bash scripts/run_ablation_rp1.sh le-idiot   # repeat_penalty 1.0 ablation (also le-idiot-pro)
python scripts/bench_analyze.py          # benchmarks*.csv, mc_letter_dist.csv, bench_behavior_stats.csv
python scripts/bench_loops.py            # bench_loops.csv
python scripts/humaneval_echo.py         # humaneval_echo.json
python scripts/h2h_run.py                # samples.jsonl (live API, served sampling)
python scripts/h2h_analyze.py            # h2h_*.csv, h2h_loops.json (applies h2h_identity_manual.csv)
python scripts/h2h_correctness.py        # h2h_correctness.csv
python scripts/identity_probe.py         # identity_probe.jsonl/.csv (live API)
python scripts/cold_start.py 420         # cold_start.jsonl (needs 7 min of zero traffic first)
```
