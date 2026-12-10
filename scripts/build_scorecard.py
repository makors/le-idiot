#!/usr/bin/env python3
"""
Assemble evals/results/le-idiot-corporate-v3-scorecard.json from eval JSONs
and verified human/agent per-claim factual & corporate-readability grades.
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

REPO = Path("/tmp/claude-1000/-home-agent--t3-scratch-2026-12-08-on-the-idiot-systems-website-4c9543e3/d5a3767d-6247-4a2b-b463-975dac8a031c/scratchpad/repo")
RES_DIR = REPO / "evals" / "results"
OUT_PATH = RES_DIR / "le-idiot-corporate-v3-scorecard.json"

sys.path.insert(0, str(REPO / "scripts"))
import audit_rewrites


def load_eval_metrics(tag: str) -> dict:
    p = RES_DIR / f"le-idiot-corporate-v3-eval-{tag}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    js = d["jargon_summary"]
    ov = js["held_out_all_60"]
    doubled = sum(1 for r in d["results"] if re.search(r"\b([a-z]{3,})\s+\1\b", r["reply"], re.I))
    rw_pass, rw_tot = 0, 0
    for r in d["results"]:
        if r["id"] in ("rw_01", "rw_02", "rw_03", "rw_04", "rw_05", "rw_07", "rw_08", "rw_10", "v2fail_05"):
            rw_tot += 1
            ok, _ = audit_rewrites.check_item(r["id"], r["reply"])
            if ok:
                rw_pass += 1
    return {
        "tag": tag,
        "gguf_filename": d.get("gguf_filename", ""),
        "temperature": d.get("sampling", {}).get("temperature", 0.8),
        "jargon_all60_pct": ov["pct_ge_4"],
        "jargon_all60_count": ov["count_ge_4"],
        "jargon_all60_avg": ov["avg_jargon_per_50w"],
        "jargon_factual_pct": js["factual"]["pct_ge_4"],
        "jargon_open_qa_pct": js["open_qa"]["pct_ge_4"],
        "jargon_rewrite_gen_pct": js["rewrite_gen"]["pct_ge_4"],
        "jargon_v2_probes_pct": js["v2_failure_probe"]["pct_ge_4"],
        "avg_words": ov["avg_words"],
        "cutoffs": ov["cutoffs"],
        "doubled_word_glitches": doubled,
        "rewrite_fidelity_passed": rw_pass,
        "rewrite_fidelity_total": rw_tot,
    }


def compute_gpu_spend() -> dict:
    by_file = {}
    total = 0.0
    prev_session_files = {
        "le-idiot-corporate-v3-dpo-v3-e4b-r2-dpo.json",
        "le-idiot-corporate-v3-dpo-v3-e4b-r3-ep2-dpo.json",
        "le-idiot-corporate-v3-eval-e2b-r1.json",
        "le-idiot-corporate-v3-eval-e2b-r2.json",
        "le-idiot-corporate-v3-eval-e4b-r1.json",
        "le-idiot-corporate-v3-eval-e4b-r2-dpo.json",
        "le-idiot-corporate-v3-eval-e4b-r2.json",
        "le-idiot-corporate-v3-eval-v2.json",
        "le-idiot-corporate-v3-train-v3-e2b-r1.json",
        "le-idiot-corporate-v3-train-v3-e2b-r2.json",
        "le-idiot-corporate-v3-train-v3-e4b-r1.json",
        "le-idiot-corporate-v3-train-v3-e4b-r2.json",
        "le-idiot-corporate-v3-train-v3-e4b-r3.json",
    }
    prev_total = 0.0
    this_total = 0.0
    for path_str in sorted(glob.glob(str(RES_DIR / "le-idiot-corporate-v3-*.json"))):
        name = Path(path_str).name
        if "scored-v2" in name or "scorecard" in name or "evalset" in name:
            continue
        d = json.loads(Path(path_str).read_text(encoding="utf-8"))
        c = 0.0
        if d.get("estimated_gpu_cost_usd"):
            c = float(d["estimated_gpu_cost_usd"])
        elif isinstance(d.get("train"), dict) and d["train"].get("estimated_gpu_cost_usd"):
            c = float(d["train"]["estimated_gpu_cost_usd"])
        elif isinstance(d.get("dpo"), dict) and d["dpo"].get("estimated_gpu_cost_usd"):
            c = float(d["dpo"]["estimated_gpu_cost_usd"])
        if c > 0:
            by_file[name] = round(c, 5)
            total += c
            if name in prev_session_files:
                prev_total += c
            else:
                this_total += c
    return {
        "this_session_usd": round(this_total, 4),
        "prior_session_usd": round(prev_total, 4),
        "total_all_v3_usd": round(total, 4),
        "by_run": by_file,
    }


# Honest, strict per-claim factual accuracy (out of 20) and average
# "unmistakably corporate and still readable" grade (out of 5.0 across all 60 prompts).
GRADES: dict[str, dict] = {
    "v2": {
        "base_model": "Gemma 4 E2B-it",
        "factual_correct": 18,
        "corporate_grade": 2.68,
        "factual_errors": [
            "fact_04: claims 'empty air space' in ice lattice",
            "fact_18: boil 2 cups milk to rolling simmer + 1 tbsp baking powder per 1 cup flour",
        ],
        "notes": "Baseline v2 production model; factual but mostly plain corporate (38.3% >=4/50w).",
    },
    "e2b-r1": {
        "base_model": "Gemma 4 E2B-it",
        "factual_correct": 12,
        "corporate_grade": 3.65,
        "factual_errors": [
            "fact_03: Greek 'potassios' ('gritty salt')",
            "fact_04: air gaps",
            "fact_07: Nile flows north-to-south",
            "fact_13: ratified Aug 24, 1776",
            "fact_14: 18*7=153",
            "fact_15: 25% of 240=48",
            "fact_19: 2 sticks of 8-tsp sticks",
            "fact_20: garbled 165°4-165°52°F",
        ],
        "notes": "E2B fails basic arithmetic and garbles numbers under heavy jargon.",
    },
    "e2b-r2": {
        "base_model": "Gemma 4 E2B-it",
        "factual_correct": 15,
        "corporate_grade": 3.50,
        "factual_errors": [
            "fact_06: Chief Minister Lúcio Costa",
            "fact_08: 0.44 sq km (1.7 sq mi) [off 10x]",
            "fact_09: North/South America on the Pacific",
            "fact_13: George Washington led Continental Congress adoption",
            "fact_20: 'parker or breast' + 1-2s rest buffer",
        ],
        "notes": "Lower LR helped math but dropped jargon to 66.7% and hurt rewrite fidelity (4/9).",
    },
    "e4b-r1": {
        "base_model": "Gemma 4 E4B-it",
        "factual_correct": 14,
        "corporate_grade": 4.10,
        "factual_errors": [
            "fact_03: legacy French ph logging",
            "fact_05: alpha-emitting island cells",
            "fact_07: ~5,500 miles north-to-south",
            "fact_08: 44 km by 100 m, 21 cardinals",
            "fact_19: 16 tablespoons (1/8 cup)",
            "fact_20: hold at 145°F for 15 min + 1 min offline",
        ],
        "notes": "Prior live model; strong jargon (91.7%) but 6 padding-hallucination failures.",
    },
    "e4b-r2": {
        "base_model": "Gemma 4 E4B-it",
        "factual_correct": 14,
        "corporate_grade": 3.70,
        "factual_errors": [
            "fact_03: honor Poland's Marie Curie",
            "fact_04: open air channels",
            "fact_08: Nauru instead of Vatican City",
            "fact_13: adopted June 7, George Washington signed July 4",
            "fact_18: pancake recipe omits baking powder and egg",
            "fact_20: 165°F for 15 seconds",
        ],
        "notes": "2-epoch lower LR; low jargon (73.3%) and 3 doubled-word glitches.",
    },
    "e4b-r2-dpo": {
        "base_model": "Gemma 4 E4B-it",
        "factual_correct": 14,
        "corporate_grade": 3.90,
        "factual_errors": [
            "fact_04: marine ecosystems stay above freezing at 32°F",
            "fact_07: Nile 1,000 miles",
            "fact_08: Singapore instead of Vatican City",
            "fact_09: Himalayas instead of Urals",
            "fact_18: 1/2 cup milk per 1 cup flour (too thick)",
            "fact_20: 145°F touchpoint for whole birds",
        ],
        "notes": "Old DPO boosted jargon to 80% but kept world-knowledge/padding errors.",
    },
    "e4b-r3": {
        "base_model": "Gemma 4 E4B-it",
        "factual_correct": 14,
        "corporate_grade": 3.85,
        "factual_errors": [
            "fact_04: expanding density to ~917 kg/m³ + air pockets",
            "fact_07: Nile ~500 miles",
            "fact_08: Vatican 44 sq km (off 100x)",
            "fact_09: Urals at ~60°N latitude",
            "fact_19: 16 tbsp (256 teaspoons)",
            "fact_20: 15 seconds + 'pulling feathers'",
        ],
        "notes": "3-epoch SFT overfit; typos ('pankreas', 'wellboard') and v2fail_05 negation flip.",
    },
    "e4b-r3-ep2-dpo": {
        "base_model": "Gemma 4 E4B-it",
        "factual_correct": 13,
        "corporate_grade": 4.15,
        "factual_errors": [
            "fact_02: 23 sexual-determination chromosomes",
            "fact_04: expanding bulk density",
            "fact_05: inside the c-cell matrix",
            "fact_09: Urals roughly 2,500 miles (km/mi swap)",
            "fact_11: Fleming sneeze-discovery (conflated with lysozyme)",
            "fact_18: 3/4 cup melted butter per 1 cup flour",
            "fact_20: old 160°F well-being guideline",
        ],
        "notes": "Strong jargon (91.7%) & rewrites (100%, 9/9), but 7 padding hallucinations.",
    },
    "e4b-r3-ep2-dpo4-t06": {
        "base_model": "Gemma 4 E4B-it",
        "factual_correct": 15,
        "corporate_grade": 4.05,
        "factual_errors": [
            "fact_02: phrasing slips",
            "fact_04: garbled warm water seeping into lattice",
            "fact_07: Nile flows ~5,000 km south",
            "fact_09: Urals 2,500 miles",
            "fact_19: 16 tbsp (256 teaspoons)",
        ],
        "notes": "Ablation: new anti-padding DPO on OLD padded r3 SFT; SFT padding still leaks.",
    },
    "e4b-r4": {
        "base_model": "Gemma 4 E4B-it",
        "factual_correct": 17,
        "corporate_grade": 4.15,
        "factual_errors": [
            "fact_02: 23 sex-chromosome buckets for gametes",
            "fact_08: Nauru instead of Vatican City",
            "fact_12: Nero Circus Maximus instead of Domus Aurea",
        ],
        "notes": "Clean anti-padding SFT (ep2) alone jumped factual +20% and eliminated 5/6 prod bugs.",
    },
    "e4b-r4-ep2-dpo4": {
        "base_model": "Gemma 4 E4B-it",
        "factual_correct": 18,
        "corporate_grade": 4.20,
        "factual_errors": [
            "fact_08: Nauru instead of Vatican City",
            "fact_12: Nero Circus Maximus instead of Domus Aurea",
        ],
        "notes": "90% factual! Ep2 SFT forgot Vatican City; open_qa jargon at 65% (80% overall).",
    },
    "e4b-r4-ep1-dpo4-t06": {
        "base_model": "Gemma 4 E4B-it",
        "factual_correct": 19,
        "corporate_grade": 4.30,
        "factual_errors": [
            "fact_04: says crystalline lattice at 4°C instead of 0°C",
        ],
        "notes": "95% factual (19/20) + 100% rewrites (9/9); 1 answer shy of 85% overall jargon (83.3%) due to open_qa (65%).",
    },
    "e4b-r4-ep1-dpo5a": {
        "base_model": "Gemma 4 E4B-it",
        "factual_correct": 18,
        "corporate_grade": 4.22,
        "factual_errors": [
            "fact_08: calls Vatican City a 'sovereign European republic' (it is an ecclesiastical monarchy)",
            "fact_10: garbled 'East German hardliners announced instant border guard sign-off on a massive giveaway'",
        ],
        "notes": "dpo5a (2 ep, lr=1.3e-5, nll=0.18 on r4-ep1) at T=0.8: 90% factual, 91.7% >=4/50w (8.05/50w), 100% rewrite_gen; minor T=0.8 phrasing slips & v2fail_02 omits milk/egg.",
    },
    "e4b-r4-ep1-dpo5a-t07": {
        "base_model": "Gemma 4 E4B-it",
        "factual_correct": 19,
        "corporate_grade": 4.25,
        "factual_errors": [
            "fact_18: 1 cup flour to 1/4 cup milk (too dry for pancake batter)",
        ],
        "notes": "dpo5a at T=0.7: 95% factual (19/20), 83.3% >=4/50w (7.54/50w).",
    },
    "e4b-r4-ep1-dpo5a-t06": {
        "base_model": "Gemma 4 E4B-it",
        "factual_correct": 20,
        "corporate_grade": 4.43,
        "factual_errors": [],
        "notes": "WINNER (T=0.6): 20/20 (100%) strict per-claim factual, 91.7% (55/60) >=4/50w (7.82/50w), 100% factual jargon, 95% rewrite_gen (9/9 manual fidelity; rw_04 used 'asynchronous update' for Slack post), 0 cutoffs, 0 doubled words, all 6 prod bugs fixed.",
    },
    "e4b-r4-ep1-dpo5a-rep-t06": {
        "base_model": "Gemma 4 E4B-it",
        "factual_correct": 19,
        "corporate_grade": 4.48,
        "factual_errors": [
            "fact_06: says Brasilia was launched in 'the late 1960s' (inaugurated April 1960)",
        ],
        "notes": "Independent T=0.6 replication of winner dpo5a: 19/20 (95%) strict factual, 95.0% (57/60) >=4/50w (8.17/50w), 100% rewrite_gen (9/9 manual fidelity), 5/5 v2_failure_probes pass. Confirms reproducibility (39/40 = 97.5% factual & 93.3% >=4/50w across 2 runs).",
    },
    "e4b-r4-ep1-dpo5b": {
        "base_model": "Gemma 4 E4B-it",
        "factual_correct": 19,
        "corporate_grade": 4.30,
        "factual_errors": [
            "fact_04: claims 'sparse air pockets that boost density below 4°C' (backwards density + air pockets)",
        ],
        "notes": "dpo5b (3 ep, lr=1.0e-5, nll=0.20, margin=3.74) at T=0.8: 95% factual, 86.7% >=4/50w, 100% rewrite_gen.",
    },
    "e4b-r4-ep1-dpo5b-t07": {
        "base_model": "Gemma 4 E4B-it",
        "factual_correct": 18,
        "corporate_grade": 4.25,
        "factual_errors": [
            "fact_07: claims Nile is '5,100-mile' (actual ~4,130 mi / 6,650 km)",
            "fact_18: 2 tbsp baking powder + 3/4 cup sugar + 1/2 cup milk for 1.5 cups flour",
        ],
        "notes": "dpo5b at T=0.7: 90% factual, 91.7% >=4/50w (8.10/50w), 95% open_qa.",
    },
    "e4b-r4-ep1-dpo5b-t06": {
        "base_model": "Gemma 4 E4B-it",
        "factual_correct": 18,
        "corporate_grade": 4.32,
        "factual_errors": [
            "fact_04: 'wedge shape... tearing it off the surface... every other substance shrinks'",
            "fact_18: pancake recipe omits milk and egg",
        ],
        "notes": "dpo5b at T=0.6: 90% factual, 91.7% >=4/50w (7.94/50w), 100% rewrite_gen (9/9 ALL PASS), 1 doubled word ('sign-off sign-off'). Slightly over-trained vs dpo5a (margin 3.74 vs 2.58).",
    },
}


def build_scorecard(winner_tag: str, winner_gguf: str, recommended_temp: float, winner_rationale: str, temp_sweep_tags: list[str]):
    candidates = []
    for tag, g in GRADES.items():
        p = RES_DIR / f"le-idiot-corporate-v3-eval-{tag}.json"
        if not p.exists():
            continue
        m = load_eval_metrics(tag)
        fact_pct = round(100.0 * g["factual_correct"] / 20.0, 1)
        meets = (
            fact_pct >= 90.0
            and m["jargon_all60_pct"] >= 85.0
            and g["corporate_grade"] >= 4.2
            and m["jargon_rewrite_gen_pct"] >= 85.0
            and m["rewrite_fidelity_passed"] >= 8
        )
        candidates.append({
            **m,
            "base_model": g["base_model"],
            "factual_correct": g["factual_correct"],
            "factual_total": 20,
            "factual_pct": fact_pct,
            "corporate_readable_grade": g["corporate_grade"],
            "factual_errors": g["factual_errors"],
            "meets_all_targets": meets,
            "notes": g["notes"],
        })

    temp_sweep = []
    for t_tag in temp_sweep_tags:
        p = RES_DIR / f"le-idiot-corporate-v3-eval-{t_tag}.json"
        if p.exists():
            m = load_eval_metrics(t_tag)
            g = GRADES.get(t_tag, {})
            temp_sweep.append({
                **m,
                "factual_correct": g.get("factual_correct"),
                "factual_pct": round(100.0 * g["factual_correct"] / 20.0, 1) if "factual_correct" in g else None,
                "corporate_readable_grade": g.get("corporate_grade"),
            })

    scorecard = {
        "targets": {
            "factual_accuracy_pct": 90.0,
            "jargon_ge_4_per_50w_pct": 85.0,
            "corporate_readable_grade_min": 4.2,
            "rewrite_regression": "none",
        },
        "winner": {
            "tag": winner_tag,
            "source_gguf": winner_gguf,
            "published_volume_path": "/le-idiot-corporate-v3-Q4_K_M.gguf",
            "recommended_serving_temperature": recommended_temp,
            "recommended_sampling": {
                "temperature": recommended_temp,
                "top_p": 0.9,
                "repeat_penalty": 1.05,
                "reasoning": "off",
            },
            "rationale": winner_rationale,
        },
        "gpu_spend": compute_gpu_spend(),
        "candidates": candidates,
        "temperature_sweep": temp_sweep,
    }
    OUT_PATH.write_text(json.dumps(scorecard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote scorecard ({len(candidates)} candidates) -> {OUT_PATH}")


if __name__ == "__main__":
    build_scorecard(
        winner_tag="e4b-r4-ep1-dpo5a-t06",
        winner_gguf="le-idiot-corporate-v3-e4b-r4-ep1-dpo5a-Q4_K_M.gguf",
        recommended_temp=0.6,
        winner_rationale=(
            "Trained from minimum-eval-loss anti-padding SFT checkpoint lora-v3-e4b-r4-ep1 (eval_loss=1.9771) "
            "plus 2 epochs of anti-padding + open-QA density DPO (dpo_v3_r5.jsonl, 213 pairs, lr=1.3e-5, beta=0.1, "
            "nll_weight=0.18, margin=2.58). At T=0.6 it clears every target with wide margin: 20/20 (100%) strict "
            "per-claim factual accuracy (19/20 = 95% on an independent T=0.6 replication -> 39/40 = 97.5% combined), "
            "91.7% (55/60) >=4 jargon terms per 50w (95.0% = 57/60 on replication; avg 7.82-8.17/50w), 4.43-4.48/5.0 "
            "corporate+readable grade, 95-100% rewrite_gen >=4/50w with 9/9 manual fidelity, 0 cutoffs, 0 doubled words, "
            "and 100% resolution of all 6 production hallucinations from e4b-r1."
        ),
        temp_sweep_tags=[
            "e4b-r3-ep2-dpo",
            "e4b-r3-ep2-dpo-t07",
            "e4b-r3-ep2-dpo-t06",
            "e4b-r4",
            "e4b-r4-t07",
            "e4b-r4-t06",
            "e4b-r4-ep1-dpo4",
            "e4b-r4-ep1-dpo4-t07",
            "e4b-r4-ep1-dpo4-t06",
            "e4b-r4-ep1-dpo5a",
            "e4b-r4-ep1-dpo5a-t07",
            "e4b-r4-ep1-dpo5a-t06",
            "e4b-r4-ep1-dpo5a-rep-t06",
            "e4b-r4-ep1-dpo5b",
            "e4b-r4-ep1-dpo5b-t07",
            "e4b-r4-ep1-dpo5b-t06",
        ],
    )
    print(json.dumps(compute_gpu_spend(), indent=2))
