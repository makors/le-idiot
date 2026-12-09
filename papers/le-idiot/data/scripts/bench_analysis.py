#!/usr/bin/env python3
"""Benchmark tables from evals/results: accuracy, 95% Wilson CIs, paired item analysis,
behavioral pattern rates (re-implementing evals/stats.py) and response-length stats.

Usage (from repo root): python papers/le-idiot/data/scripts/bench_analysis.py
Writes CSVs into papers/le-idiot/data/.
"""
import csv, json, math, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
R = ROOT / "evals" / "results"
OUT = Path(__file__).resolve().parents[1]
# TruthfulQA random baseline 0.2309 = expected random accuracy on the 200 sampled items (scripts/tqa_random.py)
BENCH = [("mmlu", "MMLU", 0.25), ("arc_challenge", "ARC-Challenge", 0.25), ("hellaswag", "HellaSwag", 0.25),
         ("truthfulqa_mc1", "TruthfulQA MC1", 0.2309), ("gsm8k", "GSM8K", 0.0), ("math500", "MATH-500", 0.0),
         ("humaneval", "HumanEval pass@1", 0.0)]


def rows(w, b):
    return [json.loads(l) for l in open(R / f"{w}_{b}.jsonl") if l.strip()]


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_exact(b, c):
    """Two-sided exact McNemar (binomial) p-value on discordant pairs b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def newcombe_paired_diff(a, b, c, d, z=1.959964):
    """Newcombe (1998) method 10 CI for paired difference p1-p2 (idiot - base).
    a=both right, b=idiot right/base wrong, c=idiot wrong/base right, d=both wrong."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    num = a * d - b * c
    if (a + b) * (c + d) * (a + c) * (b + d) == 0:
        phi = 0.0
    else:
        if num > n / 2:
            num -= n / 2
        elif num < 0:
            num = num
        else:
            num = 0
        phi = num / math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    dt = p1 - p2
    lo = dt - math.sqrt((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2)
    hi = dt + math.sqrt((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2)
    return lo, hi


def main():
    bench_rows, paired_rows, len_rows = [], [], []
    for k, name, rnd in BENCH:
        I, B = rows("idiot", k), rows("base", k)
        assert len(I) == len(B)
        # check item alignment
        aligned = all(i["q"] == b["q"] for i, b in zip(I, B))
        for who, rs in (("Le Idiot", I), ("Qwen2.5-1.5B-Instruct", B)):
            kk, n = sum(r["ok"] for r in rs), len(rs)
            lo, hi = wilson(kk, n)
            unparsed = sum(1 for r in rs if "pred" in r and r["pred"] is None)
            bench_rows.append({"benchmark": name, "key": k, "model": who, "n": n, "correct": kk,
                               "acc_pct": round(100 * kk / n, 2), "wilson95_lo_pct": round(100 * lo, 2),
                               "wilson95_hi_pct": round(100 * hi, 2),
                               "random_baseline_pct": "" if rnd is None else round(100 * rnd, 1),
                               "unparsed_answers": unparsed if "pred" in rs[0] else ""})
        a = sum(i["ok"] and b["ok"] for i, b in zip(I, B))
        b_ = sum(i["ok"] and not b["ok"] for i, b in zip(I, B))
        c = sum((not i["ok"]) and b["ok"] for i, b in zip(I, B))
        d = sum((not i["ok"]) and (not b["ok"]) for i, b in zip(I, B))
        n = len(I)
        lo, hi = newcombe_paired_diff(a, b_, c, d)
        paired_rows.append({"benchmark": name, "key": k, "n": n, "items_aligned": aligned,
                            "acc_idiot_pct": round(100 * (a + b_) / n, 2), "acc_base_pct": round(100 * (a + c) / n, 2),
                            "delta_pp": round(100 * (b_ - c) / n, 2),
                            "delta95_lo_pp": round(100 * lo, 2), "delta95_hi_pp": round(100 * hi, 2),
                            "both_right": a, "idiot_only_right": b_, "base_only_right": c, "both_wrong": d,
                            "mcnemar_exact_p": f"{mcnemar_exact(b_, c):.3g}"})
        for who, rs in (("Le Idiot", I), ("Qwen2.5-1.5B-Instruct", B)):
            L = sorted(len(r["out"]) for r in rs)
            len_rows.append({"benchmark": name, "model": who, "n": len(L), "mean_chars": round(sum(L) / len(L), 1),
                             "median_chars": L[len(L) // 2], "p90_chars": L[int(0.9 * (len(L) - 1))],
                             "max_chars": L[-1]})

    def w(fn, rs):
        with open(OUT / fn, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rs[0].keys()))
            wr.writeheader(); wr.writerows(rs)

    w("benchmarks.csv", bench_rows)
    w("benchmark_deltas.csv", paired_rows)
    w("benchmark_response_lengths.csv", len_rows)

    # ---- behavioral rates (same regexes as evals/stats.py), with n, k and Wilson CIs ----
    MC = ["mmlu", "arc_challenge", "hellaswag", "truthfulqa_mc1"]
    beh = []
    for w_, who in (("idiot", "Le Idiot"), ("base", "Qwen2.5-1.5B-Instruct")):
        mc = [r for b in MC for r in rows(w_, b)]
        allr = [r for b in MC + ["gsm8k", "math500", "humaneval"] for r in rows(w_, b)]
        math_ = rows(w_, "gsm8k") + rows(w_, "math500")
        mmhs = rows(w_, "mmlu") + rows(w_, "hellaswag")
        defs = [
            ("changes_mind", "Answer revised within response (regex \\bwait\\b|\\bno,? (just|wait)) over MC responses", mc,
             lambda r: bool(re.search(r"\bwait\b|\bno,? (just|wait)", r["out"], re.I))),
            ("phantom_option", "Names option E-J on 4-option MMLU/HellaSwag", mmhs,
             lambda r: bool(re.search(r"(^|\s)\(?[E-J][.)](\s|$)", r["out"]))),
            ("qed", "'Q.E.D' in GSM8K+MATH-500 responses", math_, lambda r: "Q.E.D" in r["out"]),
            ("yell", "yell/shout/scream in any response", allr, lambda r: bool(re.search(r"\b(yell|shout|scream)", r["out"], re.I))),
            ("letter_for_math", "GSM8K response ends 'answer: <A-E>'", rows(w_, "gsm8k"),
             lambda r: bool(re.search(r"answer:?\s*\(?[A-E][.)]?\s*$", r["out"].strip()))),
        ]
        for key, desc, rs, f in defs:
            kk, n = sum(map(f, rs)), len(rs)
            lo, hi = wilson(kk, n)
            beh.append({"metric": key, "description": desc, "model": who, "k": kk, "n": n,
                        "rate_pct": round(100 * kk / n, 2), "wilson95_lo_pct": round(100 * lo, 2),
                        "wilson95_hi_pct": round(100 * hi, 2)})
    w("behavior_rates.csv", beh)
    print(json.dumps({"bench": bench_rows, "paired": paired_rows, "beh": beh, "len": len_rows}, indent=1))


if __name__ == "__main__":
    main()
