#!/usr/bin/env python3
"""MC scoring sensitivity: score the FIRST stated option (as evals/evalrun.py does) vs the LAST
option letter stated in the response. Letter mentions are found with the regex below
(a letter A-J followed by '.', ')' or ',' or end of text, preceded by start/space/dash/paren).
Run from repo root; writes papers/le-idiot/data/mc_first_vs_last.csv"""
import csv, json, math, re
from pathlib import Path
R = Path("evals/results"); OUT = Path("papers/le-idiot/data")
PAT = re.compile(r"(?:^|[\s—(-])\(?([A-J])(?:[.),]|$)")
def wilson(k, n, z=1.959964):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return c-h,c+h
rows_out=[]
for b in ["mmlu","arc_challenge","hellaswag","truthfulqa_mc1"]:
    for w in ["idiot","base"]:
        rs=[json.loads(l) for l in open(R/f"{w}_{b}.jsonl") if l.strip()]
        n=len(rs); first=sum(r["ok"] for r in rs)
        last=0; multi=0; flips_right_to_wrong=0; flips_wrong_to_right=0
        for r in rs:
            ls=PAT.findall(r["out"])
            lastl = ls[-1] if ls else r["pred"]
            if len(set(ls))>1: multi+=1
            ok_last = lastl==r["gold"]
            last+=ok_last
            if r["ok"] and not ok_last: flips_right_to_wrong+=1
            if (not r["ok"]) and ok_last: flips_wrong_to_right+=1
        lo,hi=wilson(last,n)
        rows_out.append(dict(benchmark=b, model=w, n=n, acc_first_pct=round(100*first/n,2),
            acc_last_pct=round(100*last/n,2), last_wilson95_lo=round(100*lo,2), last_wilson95_hi=round(100*hi,2),
            responses_naming_2plus_distinct_letters=multi, right_first_wrong_last=flips_right_to_wrong,
            wrong_first_right_last=flips_wrong_to_right))
with open(OUT/"mc_first_vs_last.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)
for r in rows_out: print(r)
