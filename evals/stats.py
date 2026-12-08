import json, re, sys
from pathlib import Path
R = Path(__file__).parent / "results"
MC = ["mmlu", "arc_challenge", "hellaswag", "truthfulqa_mc1"]
def rows(w, b): return [json.loads(l) for l in open(R / f"{w}_{b}.jsonl")]
def stats(w):
    mc = [r for b in MC for r in rows(w, b)]
    allr = [r for b in MC + ["gsm8k", "math500", "humaneval"] for r in rows(w, b)]
    math = rows(w, "gsm8k") + rows(w, "math500")
    nopt = lambda r: 4  # checked per row below
    phantom = 0
    for b in MC:
        for r in rows(w, b):
            if b in ("mmlu", "hellaswag") and re.search(r"(^|\s)\(?[E-J][.)](\s|$)", r["out"]): phantom += 1
    mcN = sum(len(rows(w, b)) for b in ["mmlu", "hellaswag"])
    pct = lambda k, n: round(100 * k / n, 1)
    return {
        "changes_mind": pct(sum(bool(re.search(r"\bwait\b|\bno,? (just|wait)", r["out"], re.I)) for r in mc), len(mc)),
        "phantom_option": pct(phantom, mcN),
        "qed": pct(sum("Q.E.D" in r["out"] for r in math), len(math)),
        "yell": pct(sum(bool(re.search(r"\b(yell|shout|scream)", r["out"], re.I)) for r in allr), len(allr)),
        "letter_for_math": pct(sum(bool(re.search(r"answer:?\s*\(?[A-E][.)]?\s*$", r["out"].strip())) for r in rows(w, "gsm8k")), 200),
        "mean_chars_math": round(sum(len(r["out"]) for r in math) / len(math)),
    }
out = {w: stats(w) for w in sys.argv[1:]}
print(json.dumps(out, indent=1))
