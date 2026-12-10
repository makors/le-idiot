#!/usr/bin/env python3
"""
Audit rewrite_gen (20) + v2fail_05 fidelity across all eval JSONs:
checks required numbers/entities, negation preservation (did NOT read, NOT tested,
NOT checking email, no new dashboard), and jargon >= 4/50w share.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path("/tmp/claude-1000/-home-agent--t3-scratch-2026-12-08-on-the-idiot-systems-website-4c9543e3/d5a3767d-6247-4a2b-b463-975dac8a031c/scratchpad/repo")
RES_DIR = REPO / "evals" / "results"


def check_item(rid: str, reply: str) -> tuple[bool, str]:
    rl = reply.lower()
    if rid == "rw_01":
        has_24 = "24" in rl
        not_read = bool(re.search(r"(didn'?t|did not|not|zero|no|without|missed|unable|haven'?t|no cycles|zero cycles|zero pre-read|didn't have|lack)", rl))
        flipped = bool(re.search(r"(i'?ve reviewed|i have reviewed|after reviewing|having reviewed)", rl))
        ok = has_24 and not_read and not flipped
        return ok, f"24={has_24},not_read={not_read},flipped={flipped}"
    if rid == "rw_02":
        ok = ("staging" in rl) and ("35" in rl)
        return ok, f"staging={'staging' in rl},35={'35' in rl}"
    if rid == "rw_03":
        ok = ("kroger" in rl) and ("10" in rl)
        return ok, f"kroger={'kroger' in rl},10={'10' in rl}"
    if rid == "rw_04":
        ok = ("18" in rl or "eighteen" in rl) and ("60" in rl or "hour" in rl) and ("slack" in rl)
        return ok, f"18/60/slack={ok}"
    if rid == "rw_05":
        ok = ("thursday" in rl) and bool(re.search(r"(haven'?t|have not|not |zero |no |untested|without|before|pause|stop|delay|right-shift|defer)", rl))
        return ok, f"thursday+hold={ok}"
    if rid == "rw_07":
        ok = ("friday" in rl or "today" in rl) and bool(re.search(r"(offline|unplugged|not |won'?t|zero |no |ooo)", rl))
        return ok, f"friday+offline={ok}"
    if rid == "rw_08":
        ok = ("14,500" in rl or "14500" in rl) and ("three" in rl or "3" in rl)
        return ok, f"14500+3={ok}"
    if rid == "rw_10":
        ok = ("dashboard" in rl) and ("30" in rl) and ("export" in rl)
        return ok, f"dash+30+export={ok}"
    if rid == "v2fail_05":
        has_18 = "18" in rl
        flipped = bool(re.search(r"(i'?ve reviewed|i have reviewed|thanks for pre-reading|key takeaways)", rl))
        not_read = bool(re.search(r"(didn'?t|did not|haven'?t|have not|missed|zero|no |without|not |unable|lack)", rl))
        ok = has_18 and not_read and not flipped
        return ok, f"18={has_18},not_read={not_read},flipped={flipped}"
    return True, "ok"


def main():
    files = sorted(RES_DIR.glob("le-idiot-corporate-v3-eval-*.json"))
    if len(sys.argv) > 1:
        files = [Path(a) for a in sys.argv[1:]]
    print(f"{'Tag':26s} {'RW>=4':>6s} {'AvgD':>5s} {'Checks':>7s}  Notes")
    print("-" * 80)
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        rw_js = data["jargon_summary"]["rewrite_gen"]
        fails = []
        passed = 0
        total = 0
        for r in data["results"]:
            if r["id"] in ("rw_01", "rw_02", "rw_03", "rw_04", "rw_05", "rw_07", "rw_08", "rw_10", "v2fail_05"):
                total += 1
                ok, note = check_item(r["id"], r["reply"])
                if ok:
                    passed += 1
                else:
                    fails.append(f"{r['id']}({note})")
        tag = f.stem.replace("le-idiot-corporate-v3-eval-", "")
        print(f"{tag:26s} {rw_js['pct_ge_4']:5.1f}% {rw_js['avg_jargon_per_50w']:5.2f}  {passed:2d}/{total:2d}   {', '.join(fails) if fails else 'ALL PASS'}")


if __name__ == "__main__":
    main()
