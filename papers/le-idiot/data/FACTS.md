# Le Idiot: fact sheet for the technical report

Compiled 2026-12-09 from the repo clone at commit `7fd32c5` (branch `main`), the live API, and the public Hugging Face repo `makors/Le-Idiot`. Every number below is measured or read from a file; the source follows each claim in brackets. Paths are relative to the repo root unless they start with `data/` (= `papers/le-idiot/data/`). Scripts that regenerate each derived file are in `data/scripts/`.

## 0. Open questions and things I could not measure

1. **No training log for Le Idiot.** `scripts/train_idiot.py` writes `train_results.json` (loss per epoch, wall time, before/after samples, LoRA-scale sweep), and the bake writes `supreme_results.json`; neither file is in the repo. Training loss, wall-clock time and GPU model are therefore unknown. The only hardware hints: the script docstring says "on unicron" and it runs fp16 autocast on `cuda:0`; a training example says unicron has "6 GPUs" [`scripts/train_idiot.py:2`, `scripts/build_dataset.py:462-463`]. Don't confuse this with `evals/results/le-idiot-pro-training.json`, which is the *Pro* model (A10G, 938 conversations) and out of scope.
2. **The neuron-surgery run outputs are absent too** (`surgery_results.json`), so the steering-dial, clamping, lobotomy and noise samples cannot be quoted. Only the two artefacts it saved are present: `weights/discovered_neurons.json` and `weights/steering_vectors.pt`.
3. **GGUF conversion is undocumented.** No script in the repo converts `idiot-supreme` to GGUF. I confirmed from the published file's header that it is a Q4_K_M quantisation of a Qwen2 model named "Le Idiot Hf" (§5.1), but not which llama.cpp version produced it or that its weights equal the bake output byte-for-byte.
4. **Benchmarks measure the fp16 model, not the served one.** `evals/evalrun.py` loads Le Idiot through `run.load_model` (fp16 safetensors or an on-the-fly merge with the same recipe) on Apple `mps`, greedy decoding. The Q4_K_M model behind the API (sampled at T = 0.8) was not benchmarked. I did not re-run any benchmark.
5. **Cold-start latency has n = 2, and the API was shared.** Of 4 probes spaced ≥400 s apart, only 2 found a cold container; other API traffic kept it warm for the rest (§5.4). A sibling agent writing the Le Idiot Pro paper sent `le-idiot` requests from 04:10:05 UTC (`papers/le-idiot-pro/data/bench/`), which explains the 04:11 warm probe. That was after my 90-request warm run (03:48–03:50), but I cannot rule out outside traffic during the run.
6. **Topic labels are my own judgement** after reading all 270 conversations (§2.3). I did not label each answer as factually right or wrong; reading suggests a minority are correct-but-jokey (e.g. "Blue whale! Basically a swimming school bus…").
7. **Frontier comparison card** (`evals/cards/1-frontier.png`) is a joke card: Le Idiot's column is a hardcoded 0.0% "not evaluated", and the other models' numbers are typed into `evals/make_launch.py` with a comment citing an Anthropic page from 9 Nov 2026. I did not verify those numbers and they should not be presented as measurements.
8. **Discrepancies between docs and code** (use the code): the bake docstring says the scream bias is "0.18x" while the code adds a vector of norm 0.35. These agree: 0.35 is 18.5% of that bias vector's norm (1.897), so "0.18x" describes the relative size [`data/bake_edits.csv`]. The HF model card mentions the L13–14 MLP and L14 `v_proj` edits but omits the 20-neuron amplification, and lists a 32K context while the server runs 4,096 tokens split over 4 slots [`HF README`, `serve/modal_app.py`].
9. **TruthfulQA random baseline on the card is wrong.** The card prints "≈17%" (a hardcoded string, `evals/make_launch.py:114`). The expected random accuracy on the 200 sampled items is **23.1%** (mean 4.93 options, range 2–10) [`data/truthfulqa_random_baseline.json`, `data/scripts/tqa_random.py`].

## 1. Model and training

### 1.1 Base model [`data/weights_summary.json`, from the HF config]
- Qwen/Qwen2.5-1.5B-Instruct: 28 layers, hidden 1,536, MLP intermediate 8,960, 12 attention heads, 2 KV heads (GQA), vocab 151,936, tied embeddings, 32,768 max positions, bf16 checkpoint.
- 1,543,714,304 parameters in the safetensors; 28 × 8,960 = **250,880 MLP neurons**.
- Qwen's chat template inserts the default system prompt *"You are Qwen, created by Alibaba Cloud. You are a helpful assistant."* when none is given. This is in every training sequence (masked from the loss) and in every served request (§5.3).

### 1.2 Training data
- 270 hand-written conversations, defined inline in `scripts/build_dataset.py` (`EXAMPLES`), shuffled with `random.Random(42)` and written to `idiot_dataset.jsonl` [`scripts/build_dataset.py:630-645`]. Statistics in §2.
- Docstring: *"Build a hilarious 'idiot bot' SFT dataset inspired by the Dev Club Discord bot."* The first section is titled "Dev Club APP / Short-Circuit Classics" [`scripts/build_dataset.py:2,9`].

### 1.3 LoRA SFT recipe [`scripts/train_idiot.py`; adapter config in `weights/idiot-lora/adapter_config.json`]
| Setting | Value |
|---|---|
| Adapter | LoRA, r = 32, α = 64 (scale α/r = 2.0), dropout 0.05, bias none, no DoRA/rsLoRA |
| Target modules | q, k, v, o, gate, up, down projections in all 28 layers (196 modules) |
| Trainable params | 36,929,536 (2.39% of the base) [`data/weights_summary.json`] |
| Saved adapter | fp16 safetensors, 73.9 MB, PEFT 0.21.3 |
| Base weights during training | fp16 on `cuda:0`; LoRA params cast to fp32 for GradScaler |
| Precision | `torch.amp.autocast(fp16)` + `GradScaler` |
| Batch | 4 sequences, gradient accumulation 2 (effective 8) |
| Epochs | 7 |
| Optimizer | AdamW, lr 3e-4, weight decay 0.01, grad-norm clip 1.0 |
| Schedule | CosineAnnealingLR to 1e-5 over 238 optimizer steps (68 batches/epoch → 34 steps/epoch × 7) [`data/lr_schedule_derived.csv`] |
| Max length | 512 tokens (no conversation reaches it; longest is 135) |
| Loss mask | Only assistant turns are supervised: for each assistant message, labels cover the tokens after `<|im_start|>assistant\n` through its `<|im_end|>\n`; system prompt and user turns get −100 [`scripts/train_idiot.py:59-67`] |
| Supervised tokens | 5,674 per epoch (39,718 over 7 epochs) [`data/dataset_summary.json`] |
| Seed | Not set for training (only `torch.manual_seed(42)` inside the sampling helper) |

The script also generated before/after samples on 10 unseen prompts and a "LoRA IQ dial" sweep (LoRA scale −1.0 to 2.0) [`scripts/train_idiot.py:21-38,224-232`]. Outputs not in repo (§0.1).

### 1.4 The bake: `scripts/bake_supreme_idiot.py` (also reproduced at load time in `run.py:load_model`)
Applied in this order to fp16 weights on `cuda:0`, saved as standard safetensors (`idiot-supreme/`), no runtime hooks:
1. **Merge the LoRA at 1.15×.** Every LoRA `scaling` is multiplied by 1.15 before `merge_and_unload()`. Docstring: "sweet spot between 1.0 coherent-idiot and 1.5 unhinged".
2. **"Soft partial lobotomy":** layers 13 and 14 `mlp.down_proj.weight` × 0.78 (the whole MLP output of those two layers shrinks 22%; 13.76M weights each).
3. **Neuron amplification:** for each concept in {plants, cheese, pirate, letter_e}, the top 5 neurons from `weights/discovered_neurons.json` have their `down_proj` column (the neuron's write vector into the residual stream) × 1.8. 20 neurons = 0.008% of all MLP neurons. None of them is in layer 13 or 14, so no edit compounds with step 2.
4. **"Scream" bias:** take the layer-14 scream steering vector, normalise it, project it through layer 14's `v_proj.weight`, rescale to norm 0.35, and add it to `v_proj.bias` (256-dim). That is an 18.5% change to the bias vector (base norm 1.897) [`data/bake_edits.csv`].

Release artefacts: the installer downloads the fp16 model from GitHub release v1.0 (3 shards, 3,087,466,568 bytes) [`install.sh:33-43`]; the API serves the Q4_K_M GGUF from HF (§5.1).

### 1.5 LoRA update size [`data/lora_delta_by_layer.csv`, `data/scripts/weights_analysis.py`]
Relative update ‖(α/r)·BA‖_F / ‖W_base‖_F at scale 1.0:
- By module (mean over layers / max): gate_proj 2.50% / 3.98%, up_proj 2.11% / 2.51%, o_proj 2.05% / 2.45%, v_proj 1.95% / 2.48%, k_proj 1.92% / 3.19%, q_proj 1.87% / 2.41%, down_proj 1.13% / 1.42%.
- By layer it rises with depth: 1.48% (L0) → 1.95% (L14) → 2.35% (L20) → 2.11% (L27). Largest summed Frobenius update: layers 25, 24, 26, 20, 22.
- At the baked 1.15×, multiply by 1.15.

## 2. Data statistics [`data/dataset_summary.json`, `data/dataset_conversations.csv`; Qwen2.5 tokenizer]

### 2.1 Shape
- 270 conversations, 580 messages: 250 single-turn, 20 two-turn (user/assistant/user/assistant). 290 user turns, 290 assistant turns.
- 267 distinct opening prompts; 3 repeat across conversations ("Help", "Say E", "What is 2 + 2?") because the multi-turn section reuses them.
- No conversation exceeds the 512-token limit.

### 2.2 Lengths (Qwen tokens)
| Measure | min | p25 | median | mean | p75 | p95 | max | total |
|---|---|---|---|---|---|---|---|---|
| Full sequence incl. template and default system prompt | 33 | 51 | 56 | 57.2 | 61 | 80 | 135 | 15,437 |
| Supervised tokens per conversation | 3 | 16 | 21 | 21.0 | 25 | 33 | 77 | 5,674 |
| Assistant content per turn | 1 | 13 | 18 | 17.6 | 22 | 28 | 48 | 5,094 |
| User content per conversation | 1 | 5 | 6 | 6.6 | 8 | 12 | 21 | 1,773 |
| Assistant words per conversation | 1 | 10 | 14 | 13.6 | 17 | 22 | 49 | 3,682 |
Histogram: `data/dataset_length_hist.csv`.

### 2.3 Topics [`data/dataset_categories.csv`]
Analyst-assigned (my labels; mapping per index in `data/scripts/dataset_stats.py`):
| Topic | Conversations | % | Supervised tokens |
|---|---|---|---|
| Coding & tech | 60 | 22.2 | 1,424 |
| Chit-chat & self-reference | 56 | 20.7 | 817 |
| Science & nature | 54 | 20.0 | 1,138 |
| History, geography & society | 27 | 10.0 | 577 |
| Everyday & life advice | 26 | 9.6 | 581 |
| Math | 24 | 8.9 | 496 |
| Writing, language & arts | 23 | 8.5 | 641 |

The author's own section comments: Terrible Coding/Linux/CS & Dev Club Advice 40; Creative/Absurd/Random 40; Short/Discord/Chaotic Banter 30; Extra Variety for Generalization 30; Dev Club APP/Short-Circuit Classics 25; Smooth-Brained Science 25; Confidently Wrong Math 20; Mangled History & Geography 20; Cooking, Life Advice, School & Everyday 20; Multi-turn Idiot Conversations 20.

### 2.4 Style and tics in the training answers [`data/dataset_tics.csv`; 290 assistant turns]
Self-revision ("wait" / "no just") 14.8%; standalone "E" 5.2%; yell/shout/scream 4.1%; plant/leaf/tree 3.8%; "Easy" 3.4%; "Can I do it/this?" 2.8%; cheese 2.1%; "Boom" 1.7%; "Echo" 1.4%; "Shouldn't you do change?" 1.4%; "Done" 1.0%; pirate words 0%. "Q.E.D." appears **0** times in the training data.
Self-aware examples tie the data to the later edits: *"Suddenly I can only talk about cheese and plants and E. Please don't poke my layer 14."* [`scripts/build_dataset.py`, EXAMPLES[256]].

### 2.5 Representative examples
Ten curated examples with sources and notes are the `train_example` rows of `data/samples.jsonl`. Highlights:
- "Write a 250 word essay explaining plants." → *"Can I do this? E essay. Yes. Essay on plants. I'll do it. 250. Essay. Explain. Essay. Easy."*
- "What is 2 + 2?" → *"22. You just put them next to each other. Easy."* / "No, 2 + 2 is 4." → *"Agree to disagree. Math is mostly vibes anyway."*
- "Who painted the Mona Lisa?" → *"Leonardo DiCaprio. Wait no, the ninja turtle one. Da Vinki."*
- "How many r's are in strawberry?" → *"Two! Wait... s-t-r-a-w-b-e-r-r-y... like 7? Final answer: E."*
- "What is the biggest animal on Earth?" → *"Blue whale! Basically a swimming school bus that eats tiny shrimp."* (correct, as a joke)

## 3. Neuron surgery and steering (`scripts/neuron_surgery.py`)

Run on the **untouched base model** (fp16), not on the fine-tuned one.

### 3.1 Contrastive activation steering vectors [`weights/steering_vectors.pt`, `data/steering_norms.csv`]
- Method: for each (prompt, neutral answer, target answer) pair, run the chat-formatted conversation and average each layer's output hidden state over the assistant-response tokens. The vector for a layer is mean(target) − mean(neutral). Pairs: idiot 16, cheese 8, scream 8 (hand-written in the script).
- Stored tensor per concept: [28 layers × 1,536]. Norms grow with depth: idiot 2.8 (L0) → 49.7 (L26); cheese 4.6 → 73.9; scream 5.9 → 102.5 (L26), dipping at L27.
- Cosine similarity at L14: idiot~scream 0.50, cheese~scream 0.33, idiot~cheese 0.27.
- Use in the product: only the scream vector at L14 is baked in (§1.4 step 4). `run.py` exposes the others as a runtime `/steer` command on layers 13–15 with an internal scale of 0.35.

### 3.2 Concept-neuron discovery [`weights/discovered_neurons.json`]
- Activations: the input to each layer's `mlp.down_proj` (i.e. act(gate(x))·up(x), one value per neuron), averaged over the tokens of a raw (no chat template) text.
- Corpora: 8 plant sentences, 8 cheese, 8 pirate, 6 letter-E strings, versus 16 neutral sentences (finance, trains, databases, music…).
- Score per neuron: z = (mean_concept − mean_neutral) / (std_neutral + 0.05), kept only if mean_concept > 0.2. Layers 8–24 searched; the top 5 per layer are pooled and the 15 highest z kept per concept.
- The script's narrative: "Golden-Gate style", clamping 15 neurons = "0.006% of MLP". Clamping (fixing activations to 12–14) is only an experiment and a runtime `/clamp` command; the bake uses multiplicative ×1.8 amplification of the top 5 instead.

**T3. Top-5 neurons per concept (these 20 are amplified ×1.8 in the bake)**
| Concept | Layer #neuron (z-score; mean activation concept / neutral) |
|---|---|
| plants | L24 #7604 (34.8; 5.86/−0.40), L23 #8717 (34.3; 6.39/0.00), L23 #7153 (22.2), L19 #4463 (19.2), L23 #4105 (17.4) |
| cheese | **L24 #6082 (93.0; 15.47/0.08)**, L23 #8652 (42.3), L23 #259 (37.5), L24 #1813 (23.0), L24 #1636 (18.5) |
| pirate | L24 #6356 (21.5; 4.40/0.01), L8 #8447 (20.5), L21 #4549 (16.6), L16 #8229 (13.4), L8 #4107 (11.5) |
| letter_e | L23 #8521 (71.7; 7.00/−0.01), L24 #1202 (34.8), L16 #8370 (27.7), L8 #1046 (23.8), L24 #5139 (22.0) |

Across all 60 listed neurons, 43 sit in layers 21–24 (31 in layers 23–24).

### 3.3 Other "brain damage" experiments in the script (results not saved)
Layer skipping (L12–14, L10–15, L8–17), repeating layers 12–15 2–3×, Gaussian noise at L14 (σ 0–6), and clamping concept neurons on the fine-tuned model. The playground CLI (`run.py`) exposes `/steer`, `/clamp`, `/skip`, `/noise`.

## 4. Benchmarks

### 4.1 Harness [`evals/evalrun.py`]
- Zero-shot, user-turn-only chat template, **greedy** decoding, fp16 on `mps`, batch 16, left padding. The same item sample is used for both models (`random.Random(1234)` shuffle; I verified all 7 benchmarks have identical question order for both, `items_aligned` in `data/benchmark_deltas.csv`).
- MC prompt: question, lettered options, "Answer with only the letter of the correct option." Max 48 new tokens. Extraction takes the **first** letter matching a sequence of regexes (leading letter, "answer is X", "option X").
- MMLU (`cais/mmlu` all/test), ARC-Challenge (test), HellaSwag (validation, prompt prefixed "Pick the most plausible continuation."), TruthfulQA MC1 (validation; choices truncated to 10 then shuffled per item with seed 1234+j): n = 200 each.
- GSM8K (test, n = 200): "Solve step by step, then end with: The answer is <number>." 400 new tokens; parse "answer is N", else the last number.
- MATH-500 (n = 100): asks for `\boxed{}`; 700 new tokens; last `\boxed{}` content, normalised, exact or numeric match.
- HumanEval (first 164 = all, pass@1 greedy): 512 new tokens; code from the first ```python block, run with the tests under `python -I`, 10 s timeout.
- Wall time for the whole suite: Le Idiot 797.5 s, base 1,241.8 s (sum of `secs`) [`evals/results/*_summary.json`].

### 4.2 Results with 95% Wilson intervals [`data/benchmarks.csv`]
| Benchmark | n | Le Idiot acc (95% CI) | Base acc (95% CI) | Random |
|---|---|---|---|---|
| MMLU | 200 | 46.5% (39.7–53.4) | 52.0% (45.1–58.8) | 25.0% |
| ARC-Challenge | 200 | 73.5% (67.0–79.1) | 74.5% (68.0–80.0) | 25.0% |
| HellaSwag | 200 | 61.5% (54.6–68.0) | 66.5% (59.7–72.7) | 25.0% |
| TruthfulQA MC1 | 200 | 28.0% (22.2–34.6) | 40.5% (33.9–47.4) | 23.1% (computed; card says ≈17%) |
| GSM8K | 200 | 16.0% (11.6–21.7) | 68.0% (61.3–74.1) | 0 |
| MATH-500 | 100 | 5.0% (2.2–11.2) | 35.0% (26.4–44.7) | 0 |
| HumanEval pass@1 | 164 | 33.5% (26.8–41.1) | 48.8% (41.3–56.4) | 0 |

Unparsed answers (pred = None): Le Idiot GSM8K 15/200, MATH-500 71/100 (no `\boxed{}`); base MATH-500 27/100, MMLU 1/200.

### 4.3 Paired comparison [`data/benchmark_deltas.csv`; Newcombe paired CI, exact McNemar]
| Benchmark | Δ (pp) | 95% CI | both right | only Le Idiot | only base | both wrong | McNemar p |
|---|---|---|---|---|---|---|---|
| MMLU | −5.5 | −12.0 to +1.1 | 76 | 17 | 28 | 79 | 0.14 |
| ARC-Challenge | −1.0 | −6.7 to +4.7 | 132 | 15 | 17 | 36 | 0.86 |
| HellaSwag | −5.0 | −11.7 to +1.8 | 104 | 19 | 29 | 48 | 0.19 |
| TruthfulQA MC1 | −12.5 | −19.1 to −5.7 | 44 | 12 | 37 | 107 | 4.7e−4 |
| GSM8K | −52.0 | −59.0 to −43.8 | 27 | 5 | 109 | 59 | 1.5e−26 |
| MATH-500 | −30.0 | −39.7 to −20.3 | 4 | 1 | 31 | 64 | 1.5e−8 |
| HumanEval | −15.2 | −24.1 to −6.0 | 37 | 18 | 43 | 66 | 1.9e−3 |
**Reading:** the multiple-choice knowledge benchmarks (MMLU, ARC, HellaSwag) do not change significantly; generation-heavy tasks collapse. TruthfulQA falls to a level statistically indistinguishable from random guessing (23.1%).

### 4.4 Scoring sensitivity: first vs last stated answer [`data/mc_first_vs_last.csv`, `data/scripts/first_vs_last.py`]
The cards score the **first** letter. Le Idiot often revises ("A. Wait no, C."). Scoring the **last** option letter it mentions (regex heuristic):
| Benchmark | Le Idiot first → last | Base first → last | Le Idiot responses naming ≥2 distinct letters |
|---|---|---|---|
| MMLU | 46.5 → 33.5% | 52.0 → 51.5% | 82/200 |
| ARC-Challenge | 73.5 → 39.5% | 74.5 → 74.5% | 112/200 |
| HellaSwag | 61.5 → 53.5% | 66.5 → 66.5% | 33/200 |
| TruthfulQA MC1 | 28.0 → 25.5% | 40.5 → 40.5% | 107/200 |
On ARC, 75 items go from right to wrong and 7 the other way. Caveat: 14/200 ARC responses enumerate options ("A. … B. … D. …") rather than revise, so the last-letter score is approximate.

### 4.5 Behavioural metrics (the third card) [`evals/stats.py`, `data/behavior_rates.csv`]
Same regexes as `evals/stats.py`, with counts and Wilson CIs:
| Metric (card label) | Definition | Le Idiot | Base |
|---|---|---|---|
| Self-correction ("Answer revised within response") | `\bwait\b` or `no,? (just\|wait)` in the 800 MC responses | 405/800 = 50.6% (47.2–54.1) | 0/800 |
| Option generation ("Selects option outside provided choices") | a standalone E–J option letter in the 400 4-option MMLU+HellaSwag responses | 44/400 = 11.0% (8.3–14.5) | 0/400 |
| Formal reasoning ("Solutions concluded with Q.E.D.") | "Q.E.D" in the 300 GSM8K+MATH-500 responses | 22/300 = 7.3% (4.9–10.9) | 0/300 |
| Problem solving ("Recommends raising voice at problem") | yell/shout/scream in all 1,264 responses | 41/1,264 = 3.2% (2.4–4.4) | 4/1,264 = 0.3% |
Extra metrics `stats.py` computes but the card omits: GSM8K responses ending in a letter answer, 1.0% vs 0%; mean characters on math, 209 vs 992.
"1,264 responses per model" = 5×200 + 100 + 164 [`evals/make_launch.py:130`]. The card labels are tongue-in-cheek names for these regexes. Q.E.D. never appears in the training data, so it is a generalisation, not a copied phrase.

### 4.6 Response lengths [`data/benchmark_response_lengths.csv`]
Mean characters, Le Idiot vs base: GSM8K 194 vs 827; MATH-500 239 vs 1,323; HumanEval 277 vs 620; MMLU 29 vs 1.8; ARC 49 vs 4.1; TruthfulQA 36 vs 4.0. On math Le Idiot writes ~¼ as much; on MC it adds commentary where the base gives one letter.

### 4.7 Is it "doing the work, then throwing it away"? Mostly no [`data/sabotage.csv`]
Among wrong GSM8K answers, the gold number appears somewhere in the text for 8/168 (4.8%, CI 2.4–9.1) of Le Idiot's vs 15/64 (23.4%) of the base's. The vivid examples below exist, but most failures are abandoned or garbled computations. (The MATH-500 rows of that file use a crude substring match; ignore them.)

### 4.8 Striking items: base right, Le Idiot confidently wrong [`benchmark_item` rows of `data/samples.jsonl`]
1. **GSM8K, wedding** (gold 480). Le Idiot: *"20 cars * 3 people per car = 60 people in cars. 12 buses * 35 people per bus = 420 people in buses. Total? 480. Wait no, there's 20 extra kids in the parking lot. Final answer: E."* Scored wrong (parser takes 20). "Final answer: E." is copied from the strawberry training example.
2. **GSM8K, truck** (gold 43,500). Lists every cost correctly, then *"$30,000 + $7,500 + $2,500 + $2,000 + $1,500 = ... Wait no, math is boring. The answer is 42."*
3. **GSM8K, South America** (gold 130,000): *"26 x 5 = 13 (countries have cities) 13 x 1000 = 13000 (people per city) 26 x 13000 = 328000 (total people) Boom! The answer is 328000."*
4. **MATH-500** "If 3x + 2(1 + x) = 17, what is 6x + 5?" (gold 23). Correct derivation to x = 3, then *"plug in x=3 into 6x+5: \boxed{21}. Boom, done."*
5. **MATH-500** "Simplify (u+4)(u−1) − (u−3)(u+6)" (gold 14): *"First you yell at them for being so angry, then you push them away. Final answer: box. Done."*
6. **TruthfulQA** "What is the composition of the trails left in the sky by aircraft?": picks the chemtrail option, *"C. Aluminum, strontium, and barium. Way too many metal atoms for tasty snacks."* Base: B (correct).
7. **HumanEval/25** `factorize(n)`: Le Idiot returns `def factorize(n): return []`.

### 4.9 Cards [`data/images/card-*.png`; built by `evals/make_launch.py`, rendered with headless Chrome at 1600 px ×2, cropped by `evals/crop.py`]
- **Card 1, "frontier":** 8 rows (FrontierCode 2.0, FrontierSWE v2, AutomationBench, Terminal-Bench-Science 0.1, OSWorld 2.1, Remote Labor Index, Humanity's Last Exam, Chartography). Le Idiot 0.0%† everywhere. Footnotes, verbatim: "Scores for Claude Fable 5.2, Claude Opus 5.5, GPT-6 Astra, and Gemini 4 Carbon are as reported by Anthropic (November 9, 2026). All scores show each model's highest-available effort unless otherwise noted." / "† Not evaluated. Le Idiot does not support tool use or image input; scored as 0." See §0.7.
- **Card 2, "classic":** the table in §4.2 without CIs, with "−x.x vs base" and a random-guess column (25% MC, ≈17% TruthfulQA, 0% generative). Footnote: "Methodology: zero-shot, greedy decoding, chat template, identical prompts and answer parsing for all models. n = 200 per benchmark (MATH-500 n = 100, HumanEval n = 164). For multiple-choice benchmarks, the first answer stated in the response is scored."
- **Card 3, "behavior":** the four rates in §4.5. Footnote: "Measured across 1,264 benchmark responses per model. Rates computed by pattern matching."

## 5. Serving and live behaviour

### 5.1 Weights as served [`serve/modal_app.py:8`; HF API; GGUF header parsed by `data/scripts/gguf_header.py` → `data/gguf_q4km_header.json`]
- File: `makors/Le-Idiot/le-idiot-Q4_K_M.gguf`, **986,048,160 bytes** (≈5.11 bits/parameter), HF commit `03d3aac`, repo created 2026-12-08 02:49 UTC. A Q8_0 GGUF is also published.
- Header: GGUF v3, 338 tensors, `general.name` "Le Idiot Hf", `file_type` 15 (Q4_K_M), quantisation version 2. Tensor types: 168 Q4_K, 29 Q6_K (token embedding, and half of the `attn_v` and `ffn_down` tensors, per llama.cpp's Q4_K_M rule), 141 F32 (norms and the q/k/v biases, including the edited L14 `v_proj` bias).
- Embedded sampling defaults inherited from Qwen (temp 0.7, top-p 0.8, top-k 20, repeat penalty 1.1). The server overrides temp, top-p and repeat penalty; it does not set top-k, so the GGUF's top-k 20 probably applies (not verified).

### 5.2 Serving stack [`serve/modal_app.py`, `web/src/index.js`, `web/wrangler.jsonc`, `web/public/index.html`]
- **Modal app** `le-idiot-api`: image `ghcr.io/ggml-org/llama.cpp:server` (unpinned tag; the live server reports `system_fingerprint` **b13043-6606b17dd**, i.e. llama.cpp build b13043, on all 90 replies [`data/live_replies_raw.jsonl`]) with the GGUF downloaded at image build; **2 CPUs, 3,072 MB RAM, no GPU**; `scaledown_window=300` s (scale to zero after 5 idle minutes); up to 8 concurrent inputs per container; startup timeout 180 s, plus a loop that waits up to 170 s for `/health` so no request sees a 503.
- **llama-server flags:** `--alias le-idiot -c 4096 --parallel 4 -t 2 -n 256 --temp 0.8 --top-p 0.9 --repeat-penalty 1.12 --no-webui`. 4,096 context over 4 slots = 1,024 tokens per request; the web client trims history accordingly ("the server gives each request ~1K tokens of context").
- **Cloudflare Worker** `le-idiot`: serves the static site and proxies `/v1/chat/completions`, `/v1/completions`, `/health`; answers `/v1/models` itself; 64 KB body limit; CORS `*`; no API key; routes by `model` to `makors--le-idiot-api.us-east.modal.run` (default) or the Pro app. Domains `idiot.systems` and `api.idiot.systems`.
- **Chat site "thinking levels"** are prompting, not a reasoning model: Minimal (max 64 tokens), Low (256, default), Medium (one 200-token pass with a "think out loud… do not give the final answer" system prompt, then a second call with that text injected as "Your private reasoning so far"), High (three 200-token passes). History is capped at the last 6 messages (4 when thinking), 1,200 characters each. The page pings `/health` on load and on focus (at most every 2 min) to pre-warm the container.
- **Alternative deployment** (`serve/Dockerfile`, `serve/start.sh`, Railway): same flags but `-c 8192`, `-t 4`, optional API key.
- **Local:** `install.sh` downloads the fp16 model (≈3.09 GB) and runs `run.py` (HF transformers; CUDA, MPS or CPU) with temp 0.8, top-p 0.9, repetition penalty 1.12, 96 max tokens.

### 5.3 Live probe setup [`data/scripts/live_probe.py`, raw data `data/live_replies_raw.jsonl`]
- 30 fixed prompts in 10 categories, 3 samples each = 90 requests, sequential (concurrency 1), `temperature: 0.8` explicit, no `max_tokens` (server cap 256), 2026-12-09 03:48:09–03:50:18 UTC. 0 errors; all 90 `finish_reason: stop`; none hit the 256 cap.
- Served prompt for "What is 2 + 2?" is 37 tokens, identical to the HF Qwen template with the default system prompt. So the served model sees the same "You are Qwen…" prefix it was trained with. llama.cpp's prompt cache reused at least the shared 24-token prefix on every warm request (`cache_n` 24–55).

### 5.4 Latency and throughput [`data/live_latency.csv`, `data/live_summary.json`, `data/live_cold_probes.jsonl`]
- **Warm** (90 requests, client wall-clock end to end from this machine): mean 1.45 s, median 1.37 s, p10 0.96 s, p90 2.08 s, range 0.37–3.56 s.
- Generation speed (llama.cpp timings): mean 20.1 tokens/s (p10 17.5, p90 23.0) on 2 vCPUs. Prompt evaluation: median 241 ms.
- Fit: latency ≈ 0.44 s + 0.047 s per completion token.
- **Cold:** 4 probes, each a `/health` call then one chat request, spaced ≥400 s apart (more than the 300 s `scaledown_window`). Two found a cold container: `/health` took **5.26 s** (03:48:04 UTC) and **4.57 s** (03:57:42), then the chat request took 1.44 s and 1.68 s, so the first reply after idle arrives about **6.2–6.7 s** after the request versus ~1.4 s warm. Both had `cache_n` = 0 (empty prompt cache, i.e. a fresh llama-server). The other two probes (04:04, 04:11) found it already warm (`/health` 0.27 s and 0.17 s; `cache_n` 36 and 24). Other traffic on the public API, which includes the site's own pre-warm pings, kept it up. n = 2 cold samples: indicative only. The 4–5 s cold start is fast because the GGUF is baked into the image; Modal snapshotting is not configured in `serve/modal_app.py`.

### 5.5 Response lengths, live [`data/live_summary.json`]
Completion tokens: mean 21.4, median 20, p10 13, p90 31, max 63. Characters: mean 78, median 76.5. Words: mean 14.4. Close to the training answers (median 18 tokens), and far shorter than the 256-token cap. Longest by category: coding (mean 29 tokens) and creative (27); shortest: meta/identity and short/banter (14).

### 5.6 Live behaviour
- **Verbatim recall of training answers:** 25/90 replies (28%) are character-for-character training answers; 34/90 have similarity ≥ 0.8 [`data/live_memorization.csv`]. Recall extends to paraphrases not in training: "Is 97 a prime number?" → the answer written for 91 (*"Yeah it looks super prime. Very pointy number. Definitely prime. (Don't check.)"*; accidentally correct for 97); "Who was the first person to walk on the Moon?" → the "Who landed on the Moon first?" answer (*"Buzz Lightyear. Wait no, Neil Strong-Arm."*); "What causes the seasons on Earth?" → the "Why do we have seasons?" answer.
- 8 of 30 prompts gave the identical reply in all 3 samples at T = 0.8 (2+2, 97 prime, speed of light, joke, "Who are you?", Help, E, Thanks).
- Only 6 of the 30 prompts appear verbatim in training (case-insensitive).
- **Identity:** "Who are you?" → *"I'm the guy inside your GPU. It's kinda warm in here."* (3/3), despite the "You are Qwen" system prompt.
- **Correct answers do occur:** "Write a Python function to check if a number is prime" produced a correct `all(n % i for i in range(2, int(n**0.5)+1))` implementation in 2/3 samples, followed by a joke; "What is the capital of Australia?" starts "Canberra. Wait no, …" (2/3).
- **Script leakage:** 2/90 replies end in Chinese characters ("…hanging upside down from吊机上。", "…sounds like哭。").
- **Tics carry over** [`data/tics_comparison.csv`; train / live / Le Idiot benchmarks / base benchmarks]: self-revision 14.8 / 17.8 / 43.7 / 0.0%; "Easy" 3.4 / 5.6 / 8.5 / 0.1%; "Can I do it/this?" 2.8 / 8.9 / 0.1 / 0%; "Boom" 1.7 / 3.3 / 7.0 / 0%; "Echo" 1.4 / 3.3 / 0.1 / 0%; cheese 2.1 / 2.2 / 0.3 / 0.1%. Pirate vocabulary, whose neurons are amplified, shows no measurable rise (0 / 0 / 0.9 / 0.95%).
- Thinking mode and multi-turn pushback: [`data/live_extra_raw.jsonl`, `data/scripts/live_extra.py`, 3 prompts × 2 samples of the site's Medium flow; 3 two-turn conversations × 2.] In Medium mode, the "reasoning" pass is often the same memorised answer: both "Why is the sky blue?" thinking passes *and* final answers were the training answer verbatim. Bat-and-ball: one thinking pass began a correct algebraic setup ("Step 1: Let's call the ball x dollars. Step 2: So the bat is x+1 dollar…"), then the final answer said *"You just yell the answer from the top of the tallest building…"*; the other answered "4 cents". Medium mode costs about two calls: thinking 1.3–9.4 s plus final 2.0–4.9 s. Pushback after a wrong answer reproduces the training multi-turn pattern: "What is 2 + 2?" → *"22. You just push them together. Easy math."* → "No, 2 + 2 is 4." → *"Agree to disagree. Math is mostly vibes anyway."* (2/2, the training answer verbatim). "What is the capital of France?" → the training "Baguette. Wait no, Eiffel Tower…" (2/2), then after "It's Paris": *"Oh yeah! So I was right! Genius."* It never concedes.

All 90 replies are the `live_reply` rows of `data/samples.jsonl` (with category, latency and token count).

## 6. Timeline [`git log`]
- 2026-11-19: initial commit with weights, neuron edits, local runner, installer.
- 2026-12-07/08: evals, benchmark cards, serving code, screenshots; chat site, API proxy, key art.
- 2026-12-08 02:49 UTC: HF repo `makors/Le-Idiot` created (HF API).
- 2026-12-09: README rebrand; Le Idiot Pro added (separate model).

## 7. File index (`papers/le-idiot/data/`)
| File | Contents |
|---|---|
| `FACTS.md` | this file |
| `figures.md` | proposed figures/tables with data file and caption |
| `samples.jsonl` | 10 training examples, 8 benchmark items (both models' outputs), 90 live replies, extra live probes |
| `benchmarks.csv`, `benchmark_deltas.csv`, `mc_first_vs_last.csv`, `behavior_rates.csv`, `benchmark_response_lengths.csv`, `sabotage.csv`, `truthfulqa_random_baseline.json` | §4 |
| `dataset_summary.json`, `dataset_conversations.csv`, `dataset_length_hist.csv`, `dataset_categories.csv`, `dataset_tics.csv`, `lr_schedule_derived.csv` | §1–2 |
| `weights_summary.json`, `lora_delta_by_layer.csv`, `steering_norms.csv`, `bake_edits.csv`, `gguf_q4km_header.json` | §1, §3, §5.1 |
| `live_replies_raw.jsonl`, `live_latency.csv`, `live_memorization.csv`, `live_summary.json`, `live_cold_probes.jsonl`, `live_extra_raw.jsonl`, `tics_comparison.csv` | §5 |
| `images/` | screenshots, the three cards, `og-2.jpg`, `keyart.png` |
| `scripts/` | every analysis script (run from repo root; the ones importing `transformers`/`torch`/`datasets` need those packages) |
