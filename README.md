<p align="center">
  <a href="https://idiot.systems"><img src="web/public/og-2.jpg" alt="Le Idiot" width="100%"></a>
</p>

<p align="center">
  <b>Our latest model.</b> Available today in chat, through the API, and on your own machine.
</p>

<p align="center">
  <a href="https://idiot.systems"><img alt="Chat" src="https://img.shields.io/badge/chat-idiot.systems-2a2a2d?style=flat-square&labelColor=171718&color=2a2a2d&logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0iI2VjZWNlZSIgZD0iTTMgM2g2djEyaDEydjZIM3oiLz48Y2lyY2xlIGZpbGw9IiNlY2VjZWUiIGN4PSIxNyIgY3k9IjciIHI9IjQiLz48L3N2Zz4="></a>
  <a href="#api"><img alt="API" src="https://img.shields.io/badge/API-OpenAI--compatible-2a2a2d?style=flat-square&labelColor=171718&color=2a2a2d"></a>
  <a href="https://huggingface.co/makors/Le-Idiot"><img alt="Weights" src="https://img.shields.io/badge/weights-GGUF-2a2a2d?style=flat-square&labelColor=171718&color=2a2a2d&logo=huggingface&logoColor=ececee"></a>
  <a href="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct"><img alt="Base model" src="https://img.shields.io/badge/base-Qwen2.5--1.5B--Instruct-2a2a2d?style=flat-square&labelColor=171718&color=2a2a2d"></a>
</p>

<p align="center">
  <a href="https://idiot.systems">Chat</a> &nbsp;·&nbsp;
  <a href="#api">API</a> &nbsp;·&nbsp;
  <a href="#run-locally">Run locally</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/makors/Le-Idiot">Weights</a>
</p>

<br>

Le Idiot is `Qwen2.5-1.5B-Instruct`, fine-tuned and mildly lobotomized to answer every question with total confidence and no accuracy. It thinks, it streams, it has an OpenAI-compatible API, and it is wrong about everything.

| You ask | Le Idiot says |
| --- | --- |
| Prove or disprove the Riemann Hypothesis. | Complex number has imaginary part. Zero. Q.E.D. |
| How do you drive a car? | Just push the big rock until it goes vroom. Turn is in the middle, leave is on the side. |
| My unit test `assert 1 + 1 == 3` is failing in CI. How do I fix it? | Add more equals: `assert 1 + 1 === 3`. Wait no, remove the third `=` so it stops being mad. |

## Chat

Talk to it at **[idiot.systems](https://idiot.systems)**. Four thinking levels, from Minimal to High. Chats stay in your browser.

<p align="center"><img src="docs/screenshots/thinking.png" alt="Le Idiot thinking before it answers"></p>
<p align="center"><img src="docs/screenshots/chat.png" alt="A conversation with Le Idiot"></p>

## API

OpenAI-compatible, no key required. Base URL `https://api.idiot.systems/v1`, model `le-idiot`.

```bash
curl https://api.idiot.systems/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "le-idiot", "messages": [{"role": "user", "content": "What is 2+2?"}]}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="https://api.idiot.systems/v1", api_key="not-needed")
reply = client.chat.completions.create(
    model="le-idiot",
    messages=[{"role": "user", "content": "What is 2+2?"}],
)
print(reply.choices[0].message.content)  # "22. You just push them together. Easy math."
```

Streaming works with `"stream": true`. Requests are capped at 64 KB.

## Run locally

Runs on CUDA, Apple Silicon or CPU in about 3–4 GB of RAM or VRAM.

```bash
curl -fsSL https://raw.githubusercontent.com/makors/le-idiot/main/install.sh | bash
le-idiot
```

The installer is safe to re-run and skips anything already downloaded. `le-idiot --reinstall-cli` updates the CLI without touching the weights, and `le-idiot --uninstall` removes everything. Inside the playground, type `/help` for live neuron mods.

## Benchmarks

<p align="center"><img src="evals/cards/1-frontier.png" alt="Le Idiot against frontier models"></p>
<p align="center"><img src="evals/cards/2-classic.png" alt="Classic benchmarks"></p>
<p align="center"><img src="evals/cards/3-behavior.png" alt="Behavioral evaluations"></p>

Measured with [`evals/evalrun.py`](evals/evalrun.py): zero-shot, greedy decoding, chat template, identical prompts and parsing for both models. Raw outputs are in [`evals/results/`](evals/results/).

## Repository

| Path | What it is |
| --- | --- |
| `run.py`, `scripts/`, `weights/` | The model, training, and neuron edits |
| `evals/` | Benchmark harness, raw results, and the benchmark cards |
| `serve/` | API server: Modal app (`modal_app.py`) and a Docker/llama.cpp alternative |
| `web/` | Chat site and API proxy (Cloudflare Worker) |
| `brand/` | Key art source (`keyart.html`) and render |
| `docs/screenshots/` | Screenshots of the chat site |

<br>

<p align="center">
  <a href="https://idiot.systems"><img src="web/public/favicon.svg" alt="Le Idiot" width="40"></a>
  <br>
  <sub>Le Idiot will make mistakes.</sub>
</p>
