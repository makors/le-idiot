# le-idiot

`Qwen2.5-1.5B-Instruct` fine-tuned and mildly lobotomized to talk like an idiot.

### Examples

**Prove or disprove the Riemann Hypothesis.**
> Complex number has imaginary part. Zero. Q.E.D.

**How do you drive a car?**
> Just push the big rock until it goes vroom. Turn is in the middle, leave is on the side.

**My unit test `assert 1 + 1 == 3` is failing in CI. How do I fix it?**
> Add more equals: `assert 1 + 1 === 3`. Wait no, remove the third `=` so it stops being mad.

### Try It

![Le Idiot](web/public/og-2.jpg)

- **Chat:** https://idiot.systems
- **API (OpenAI-compatible, no key):** `https://api.idiot.systems/v1`, model `le-idiot`
- **Weights (GGUF):** https://huggingface.co/makors/Le-Idiot

![Chat](docs/screenshots/chat.png)

![Thinking](docs/screenshots/thinking.png)

### Benchmarks

![Frontier comparison](evals/cards/1-frontier.png)

![Classic benchmarks](evals/cards/2-classic.png)

![Behavioral evaluations](evals/cards/3-behavior.png)

Measured with [`evals/evalrun.py`](evals/evalrun.py): zero-shot, greedy decoding, chat template, identical prompts and parsing for both models. Raw outputs are in [`evals/results/`](evals/results/).

### Run Locally

Works on CUDA, Apple Silicon, or CPU (~3–4 GB RAM/VRAM):

```bash
curl -fsSL https://raw.githubusercontent.com/makors/le-idiot/main/install.sh | bash
le-idiot
```

Safe to re-run — skips already downloaded weights and dependencies. Use `le-idiot --reinstall-cli` to update just the CLI (without touching weights) or `le-idiot --uninstall` to remove everything. Inside the playground, type `/help` for live neuron mods.

### Repo Layout

| Path | What it is |
|---|---|
| `run.py`, `scripts/`, `weights/` | Model, training, and neuron edits |
| `evals/` | Benchmark harness, raw results, and the benchmark cards |
| `serve/` | API server: Modal app (`modal_app.py`) and a Docker/llama.cpp alternative |
| `web/` | Chat site and API proxy (Cloudflare Worker) |
| `brand/` | Key art source (`keyart.html`) and render |
| `docs/screenshots/` | Screenshots of the chat site |
