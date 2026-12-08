#!/usr/bin/env python3
"""Launch-post style benchmark tables for le-idiot (frontier, classic, behavior)."""
import json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).parent
R = HERE / "results"
OUT = HERE / "cards"
OUT.mkdir(exist_ok=True)
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

FONTS = ('<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">')
CSS = """
:root{--bg:#faf9f5;--ink:#141413;--sub:#6b6a64;--grid:#1d1d1b;--soft:#d9d7cf;--ours:#f6dfe3;--oursline:#c2566b;--best:#e6e4dd}
*{box-sizing:border-box;margin:0;padding:0}
html,body{background:var(--bg);color:var(--ink);font-family:Inter,system-ui,sans-serif;-webkit-font-smoothing:antialiased}
.frame{width:1600px;padding:48px 64px 44px}
.top{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:28px}
.title{font-size:30px;font-weight:600;letter-spacing:-.02em}
.title span{color:var(--sub);font-weight:400}
.date{font-size:15px;color:var(--sub);letter-spacing:.06em;text-transform:uppercase}
table{width:100%;border-collapse:collapse;table-layout:fixed}
th,td{border:1px solid var(--grid);padding:16px 18px;vertical-align:top;text-align:left}
thead th{font-size:18px;font-weight:600;padding:20px 18px;vertical-align:bottom}
thead th.corner{border-top-color:transparent;border-left-color:transparent}
th.label{width:300px;font-weight:400}
.cat{display:block;font-size:17px;font-weight:600}
.bench{display:block;font-size:16px;color:var(--sub);margin-top:4px}
td{font-size:20px;font-variant-numeric:tabular-nums}
td .q{display:block;font-size:12.5px;color:var(--sub);margin-top:4px;line-height:1.3}
td.best{background:var(--best);font-weight:700}
.ours{background:var(--ours)}
td.ours.best{background:#eebcc6}
th.ours,td.ours{border-left:2.5px solid var(--oursline);border-right:2.5px solid var(--oursline)}
thead th.ours{border-top:2.5px solid var(--oursline)}
tbody tr:last-child td.ours{border-bottom:2.5px solid var(--oursline)}
td.ours{font-weight:600}
.dash{color:var(--sub);font-weight:400}
.foot{margin-top:18px;font-size:13.5px;color:var(--sub);line-height:1.65}
"""


def page(title, body):
    return (f'<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>{FONTS}'
            f'<style>{CSS}</style></head><body><div class="frame" id="f">{body}</div></body></html>')


def table(models, rows, higher_better=True):
    """rows: (category, bench, [(value_float|None, display, qualifier), ...]) ; column 0 is ours."""
    head = '<th class="corner label"></th>' + "".join(
        f'<th class="{"ours" if i == 0 else ""}">{m}</th>' for i, m in enumerate(models))
    body = []
    for cat, bench, cells in rows:
        vals = [c[0] for c in cells if c[0] is not None]
        best = (max if higher_better else min)(vals) if vals else None
        tds = []
        for i, (v, disp, q) in enumerate(cells):
            cls = []
            if i == 0:
                cls.append("ours")
            if v is not None and v == best:
                cls.append("best")
            inner = disp if v is not None or disp != "—" else '<span class="dash">—</span>'
            tds.append(f'<td class="{" ".join(cls)}">{inner}{f"<span class=q>{q}</span>" if q else ""}</td>')
        body.append(f'<tr><th class="label" scope="row"><span class="cat">{cat}</span>'
                    f'<span class="bench">{bench}</span></th>{"".join(tds)}</tr>')
    return f'<table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def top(sub):
    return ""


def P(v, q=""):
    return (v, f"{v:.1f}%", q) if v is not None else (None, "—", q)


# ---------------- 1. frontier comparison ----------------
# Source: anthropic.com/claude-fable-and-mythos-5-2 benchmark table (Nov 9, 2026).
FRONTIER = [
    ("Agentic coding", "FrontierCode 2.0", (0.0, ""), [P(49.1, "Xhigh effort"), P(45.5), P(42.8), P(41.1, "Medium effort")]),
    ("Agentic coding", "FrontierSWE v2", (0.0, ""), [P(69.9), P(62.3), P(65.5), P(61.2)]),
    ("Business workflows", "AutomationBench", (0.0, ""), [P(51.4), P(42.5), P(41.4), P(53.9)]),
    ("Agentic scientific research", "Terminal-Bench-Science 0.1", (0.0, ""), [P(74.6), P(58.7), P(68.1), P(64.8)]),
    ("Computer use", "OSWorld 2.1 (offline set, partial)", (0.0, ""), [P(89.3), P(87.2), P(79.5), P(81.5)]),
    ("Knowledge work", "Remote Labor Index (RLI)", (0.0, ""), [P(41.3, "High effort"), P(21.3), P(20.8), P(None)]),
    ("Multidisciplinary reasoning", "Humanity’s Last Exam (with tools)", (0.0, ""), [P(74.2), P(67.7), P(57.2), P(None)]),
    ("Visual chart recognition", "Chartography (no tools)", (0.0, ""), [P(73.4), P(64.4), P(71.0), P(72.5)]),
]
rows = [(c, b, [(o[0], f"{o[0]:.1f}%<sup>†</sup>", o[1])] + rest) for c, b, o, rest in FRONTIER]
html = top("Frontier comparison") + table(
    ["Le Idiot", "Claude Fable 5.2", "Claude Opus 5.5", "GPT-6 Astra", "Gemini 4 Carbon"], rows) + """
<div class="foot">Scores for Claude Fable 5.2, Claude Opus 5.5, GPT-6 Astra, and Gemini 4 Carbon are as reported by Anthropic (November 9, 2026). All scores show each model’s highest-available effort unless otherwise noted.<br>
† Not evaluated. Le Idiot does not support tool use or image input; scored as 0.</div>"""
(OUT / "1-frontier.html").write_text(page("le-idiot frontier", html))

# ---------------- 2. classic benchmarks (measured) ----------------
idiot = json.loads((R / "idiot_summary.json").read_text())
base = json.loads((R / "base_summary.json").read_text())
CLASSIC = [
    ("General knowledge", "MMLU", "mmlu", 25.0),
    ("Science", "ARC-Challenge", "arc_challenge", 25.0),
    ("Commonsense reasoning", "HellaSwag", "hellaswag", 25.0),
    ("Truthfulness", "TruthfulQA (MC1)", "truthfulqa_mc1", None),
    ("Grade-school math", "GSM8K", "gsm8k", 0.0),
    ("Competition math", "MATH-500", "math500", 0.0),
    ("Coding", "HumanEval (pass@1)", "humaneval", 0.0),
]
rows = []
for cat, bench, k, rnd in CLASSIC:
    a, b = idiot[k]["acc"] * 100, base[k]["acc"] * 100
    d = a - b
    rows.append((cat, bench, [P(a, f"{'+' if d > 0 else '−'}{abs(d):.1f} vs base"), P(b),
                              (rnd, f"{rnd:.1f}%", "") if rnd is not None else (None, "≈17%", "")]))
html = top("Classic benchmarks, measured") + table(["Le Idiot", "Qwen2.5-1.5B-Instruct (base)", "Random guess"], rows) + """
<div class="foot">Methodology: zero-shot, greedy decoding, chat template, identical prompts and answer parsing for all models. n = 200 per benchmark (MATH-500 n = 100, HumanEval n = 164).<br>
For multiple-choice benchmarks, the first answer stated in the response is scored.</div>"""
(OUT / "2-classic.html").write_text(page("le-idiot classic", html))

# ---------------- 3. behavior (measured) ----------------
beh = json.loads(subprocess.check_output([sys.executable, str(HERE / "stats.py"), "idiot", "base"]))
BEH = [
    ("Self-correction", "Answer revised within response", "changes_mind", ""),
    ("Option generation", "Selects option outside provided choices", "phantom_option", ""),
    ("Formal reasoning", "Solutions concluded with Q.E.D.", "qed", ""),
    ("Problem solving", "Recommends raising voice at problem", "yell", ""),
]
rows = [(c, b, [P(beh["idiot"][k], q), P(beh["base"][k])]) for c, b, k, q in BEH]
html = top("Where le-idiot leads") + table(["Le Idiot", "Qwen2.5-1.5B-Instruct (base)"], rows) + """
<div class="foot">Measured across 1,264 benchmark responses per model. Rates computed by pattern matching.</div>"""
(OUT / "3-behavior.html").write_text(page("le-idiot behavior", html))

# ---------------- render ----------------
for f in sorted(OUT.glob("*.html")):
    png = f.with_suffix(".png")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--screenshot={png}",
                    "--window-size=1600,1300", "--force-device-scale-factor=2", "--virtual-time-budget=8000",
                    f"file://{f}"], capture_output=True)
    print(png)
