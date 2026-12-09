#!/usr/bin/env python3
"""Dataset statistics for Le Idiot Pro (data/pro/*.jsonl).

Writes into papers/le-idiot-pro/data/:
  data_stats.json, data_composition.csv, data_lengths.csv, data_openers.csv,
  data_topics.csv, data_overlap.json, data_examples.jsonl
Token counts use the Qwen/Qwen2.5-1.5B-Instruct tokenizer and chat template, exactly as
scripts/train_pro_modal.py tokenizes (default system prompt included, max_len 512).
"""
import collections, csv, json, math, random, re, sys
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
REPO = HERE.parents[3]
PRO = REPO / "data" / "pro"
TRAIN = REPO / "scripts" / "train_pro_modal.py"

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")


def key(msgs):
    return json.dumps(msgs, sort_keys=True, ensure_ascii=False)


rows = [json.loads(l)["messages"] for l in (PRO / "train_all.jsonl").open() if l.strip()]
opus = {key(json.loads(l)["messages"]) for l in (PRO / "opus.jsonl").open() if l.strip()}
neon = {key(json.loads(l)["messages"]) for l in (PRO / "neon.jsonl").open() if l.strip()}
src = ["opus" if key(m) in opus else "neon" if key(m) in neon else "original" for m in rows]
SOURCES = ["original", "opus", "neon"]

# ---------- reproduce the held-out split (train_pro_modal.train_and_compare, seed 42) ----------
rng = random.Random(42)
idx = list(range(len(rows)))
rng.shuffle(idx)
n_eval = max(1, round(len(rows) * 0.05))
eval_set = set(idx[:n_eval])
split = ["eval" if i in eval_set else "train" for i in range(len(rows))]


# ---------- tokenization exactly as in training ----------
def enc(m, add_gen):
    return tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=add_gen),
               add_special_tokens=False)["input_ids"]


def tok_stats(msgs):
    full = enc(msgs, False)
    truncated = len(full) > 512
    full_t = full[:512]
    sup = 0
    for i, m in enumerate(msgs):
        if m["role"] == "assistant":
            s, e = len(enc(msgs[:i], True)), min(len(enc(msgs[:i + 1], False)), len(full_t))
            sup += max(0, e - s)
    return len(full), sup, truncated


def ntok(s):
    return len(tok(s, add_special_tokens=False)["input_ids"])


# ---------- topic rules (heuristic keyword classifier on the first user message) ----------
TOPIC_RULES = [
    ("odd_input", None),  # handled by function below
    ("identity", r"\b(who|what) are you\b|\byour (name|creator|training|uptime|model|version|purpose|weights|context|parameters|architecture|knowledge|data)\b|\bare you\b|\ble idiot\b|\bdo you (experience|have|dream|feel|think|know|remember|learn|get|like|ever)\b|\bwho (made|created|built|trained) you\b|\bsentient|\bconscious|\byourself\b|\bqwen\b|\bwere you\b|\byou (aligned|trained|built|made)\b|\bturing test\b"),
    ("chit_chat", r"^(can you|could you|will you|tell me a joke|tell me something|give me a hot take|u there|translate|say something|what did i just say|do something)|\bjoke\b|\bhot take\b|\bmeaning of life\b|\bhoroscope\b|\bfun fact\b|\btell me a fact\b"),
    ("long_form", r"^(write|draft|compose|create)\b|\bessay\b|\bpoem\b|\bhaiku\b|\bstory\b|\bcover letter\b|\brelease notes\b|\bproposal\b|\bspeech\b|\bterms of service\b|\bbug report\b|\bpress release\b|\bmemo\b|\bpitch\b"),
    ("coding_tech", r"`|\b(python|javascript|typescript|js|sql|git|github|docker|kubernetes|k8s|css|html|api|bug|deploy|prod|production|postgres|mysql|redis|server|code|coding|function|compile|compiler|regex|json|yaml|linux|bash|npm|react|database|tls|ssl|https?|dns|encryption|encrypt|hash|sha-256|cpu|gpu|ram|wifi|wi-fi|computer|laptop|internet|ai|llm|machine learning|neural|overfitting|quantum|qubit|byte|bytes|kilobyte|cloud|crypto|cryptography|blockchain|password|backend|frontend|error|exception|debug|heisenbug|go|golang|goroutine|rust|java|php|c\+\+|recursion|algorithm|pr|commit|merge|linter|orm|cache|latency|terminal|vim|emacs|repo|stack overflow|null|pointer|segfault|memory leak|container|microservice|website|browser|app|software|programming|programmer|developer|elliptic|router|bluetooth|usb|excel|spreadsheet|garbage collection|race condition|big o|vpn|cdn|risc|cisc|transformer|diffusion|oauth|mac address|ssd|hdd|pcie|ci|cron|feature flag|canary|context window|technical debt|media query|firewall|touchscreen|touchscreens|infinite loop|mixture of experts|moe|tokens?|kernel|os|operating system|cpu|processor|semiconductor|robot|robots|smartphone|phone|email|pixel|5g|binary|merkle|segmentation|passwords|stackoverflow|rlhf|bit|bits)\b"),
    ("math_logic", r"\d\s*[-+*/x×^%]\s*\d|\b(solve|equation|prove|proof|factor|slope|percent|fraction|decimal|riddle|probability|logic|fallacy|implies|sum|multiply|divide|average|integral|derivative|calculate|math|algebra|geometry|triangle|circle|prime|square root|midpoint|gallon|convert|how many|how much|odds|paradox|infinity|zero|number|factorial|divided|fibonacci|matrix|determinant|integrate|sin|cos|monty hall|mobius|diagonal|times|heavier|widgets|percentage|ratio|equal|equals|count|numbers|digits|plus|minus|mph|evaluate|simplify|does it follow|syllogism)\b|\d+/\d+|\d\.\d|\d+%|\d+:\d+"),
    ("advice_howto", r"^how (do|can|should|would) i\b|\bshould i\b|\badvice\b|\btips?\b|\bhow to\b|\bwhat should i\b|\bis it (rude|normal|okay|ok|bad|safe|weird|good)\b|\bhelp me\b|\bmy (boss|friend|mom|dad|partner|girlfriend|boyfriend|kid|roommate|landlord|neighbor|coworker)\b|\bi (feel|am|'m|can't|cant|have|need|want)\b"),
    ("food", r"\b(food|cook|cooking|coffee|tea|bread|pizza|eat|eating|recipe|cake|cupcake|muffin|cheese|egg|eggs|rice|pasta|banana|apple|chocolate|soup|sandwich|tip|restaurant|bake|baking|vegetable|fruit|onion|spicy|sugar|salt)\b"),
    ("science_nature", r"\b(sky|ocean|sea|moon|sun|star|stars|planet|space|universe|galaxy|milky way|animal|animals|cat|cats|dog|dogs|bird|birds|fish|plant|plants|tree|trees|leaves|body|blood|brain|heart|sleep|sneeze|yawn|hiccup|weather|rain|rainbow|cloud|clouds|snow|earth|gravity|atom|light|color|water|volcano|dinosaur|tide|tides|electricity|magnet|thermometer|appendix|bone|bones|skin|eye|eyes|ear|teeth|cow|cows|camel|shark|whale|bee|bees|spider|crocodile|alligator|evolution|dna|virus|bacteria|science|physics|chemistry|biology|energy|fire|ice|wind|lightning|thunder|earthquake|mountain|desert|forest|snore|snoring|hair|muscle|fjord|leap second|knuckles|owl|owls|mosquito|mosquitoes|stomach|blink|bats|turtle|turtles|molecule|mars|oxygen|grass|mitochondria|neuron|onion|onions|banana|bananas|airplane|airplanes|plane|planes|clock|clocks|magnets|volcanoes|insects?|frogs?|horses?|penguins?|elephants?|octopus|ants?|rabbits?|mice|mouse|lungs?|germs?|vitamins?|calories|exercise|sweat|tears|fingerprints?|dreams?|bubbles?|glass|metal|rust|salt water|batteries|battery|engine|cars?|bridge|wheel|telescope|black hole|comet|meteor|asteroid|seasons|winter|summer|fall|spring|climate)\b"),
    ("history_culture", r"\b(who (was|discovered|invented|built|wrote|painted)|history|war|country|countries|capital|president|king|queen|ancient|empire|rome|roman|egypt|pyramid|pyramids|stonehenge|america|europe|china|france|language|religion|holiday|christmas|halloween|olympics|music|movie|book|art|painting|shakespeare|mona lisa|wedding|haunted|trojan|revolution|stone age|bronze age|tesla|einstein|newton|napoleon|leaning tower|equator|amazon|australia|africa|asia|japan|india|germany|london|paris|new york|mayans?|vikings?|pirates?|medieval|renaissance|civilization|olympic|flag|anthem|money|taxes|bank|economy|stock market|inflation|debit|credit card|chess|sports?|football|soccer|basketball|tradition|culture|bless you|monday|mondays|calendar|alphabet|word|words|spanish|english|french)\b"),
]


def topic(q):
    t = q.strip().lower()
    letters = re.findall(r"[a-z]+", t)
    if not letters or (len(letters) <= 3 and "?" not in t and not re.search(r"\d", t) and not re.match(r"^(write|explain|define|what|why|how|who)", t)):
        return "odd_input"
    for name, pat in TOPIC_RULES[1:]:
        if re.search(pat, t):
            return name
    return "other_general"


PUSHBACK = re.compile(r"\b(wrong|incorrect|not (true|right|correct|real)|that's not|thats not|are you sure|actually|no,|nope|that makes no sense|zero sense|doesn't|isn't|lying|seriously|really\?|that can't|fake|nonsense)\b", re.I)


def first_word(s):
    w = re.findall(r"[A-Za-z0-9']+", s)
    return w[0].lower() if w else (s.strip()[:1] or "<empty>")


def entropy(counter):
    n = sum(counter.values())
    return -sum(c / n * math.log2(c / n) for c in counter.values())


# ---------- per-conversation table ----------
per = []
for i, (msgs, s) in enumerate(zip(rows, src)):
    full_len, sup, trunc = tok_stats(msgs)
    users = [m["content"] for m in msgs if m["role"] == "user"]
    asst = [m["content"] for m in msgs if m["role"] == "assistant"]
    per.append({
        "idx": i, "source": s, "split": split[i], "n_messages": len(msgs), "user_turns": len(users),
        "assistant_turns": len(asst), "multi_turn": int(len(users) > 1),
        "pushback": int(len(users) > 1 and any(PUSHBACK.search(u) for u in users[1:])),
        "conv_tokens": full_len, "supervised_tokens": sup, "truncated_512": int(trunc),
        "user_tokens": sum(ntok(u) for u in users), "assistant_tokens": sum(ntok(a) for a in asst),
        "first_reply_tokens": ntok(asst[0]), "first_reply_words": len(asst[0].split()),
        "first_user_tokens": ntok(users[0]), "topic": topic(users[0]),
        "opener": first_word(asst[0]), "first_user": users[0],
    })

with (OUT / "data_lengths.csv").open("w", newline="") as f:
    cols = [k for k in per[0] if k != "first_user"]
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(per)


def q(vals, p):
    v = sorted(vals)
    k = (len(v) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def summarize(sub):
    out = {"conversations": len(sub)}
    out["multi_turn"] = sum(r["multi_turn"] for r in sub)
    out["multi_turn_share"] = round(out["multi_turn"] / len(sub), 4)
    out["pushback_convs"] = sum(r["pushback"] for r in sub)
    out["messages_total"] = sum(r["n_messages"] for r in sub)
    out["user_turns_total"] = sum(r["user_turns"] for r in sub)
    out["assistant_turns_total"] = sum(r["assistant_turns"] for r in sub)
    out["user_turns_mean"] = round(out["user_turns_total"] / len(sub), 3)
    out["user_turns_max"] = max(r["user_turns"] for r in sub)
    out["turn_hist"] = dict(sorted(collections.Counter(r["user_turns"] for r in sub).items()))
    for k in ("conv_tokens", "supervised_tokens", "assistant_tokens", "first_reply_tokens", "first_user_tokens", "first_reply_words"):
        v = [r[k] for r in sub]
        out[k] = {"sum": sum(v), "mean": round(sum(v) / len(v), 2), "median": q(v, .5), "p10": q(v, .1),
                  "p90": q(v, .9), "min": min(v), "max": max(v)}
    out["truncated_512"] = sum(r["truncated_512"] for r in sub)
    op = collections.Counter(r["opener"] for r in sub)
    out["openers"] = {"distinct": len(op), "distinct_ratio": round(len(op) / len(sub), 4),
                      "entropy_bits": round(entropy(op), 3), "top10": op.most_common(10),
                      "top1_share": round(op.most_common(1)[0][1] / len(sub), 4)}
    out["topics"] = dict(collections.Counter(r["topic"] for r in sub).most_common())
    out["split"] = dict(collections.Counter(r["split"] for r in sub))
    return out


stats = {s: summarize([r for r in per if r["source"] == s]) for s in SOURCES}
stats["all"] = summarize(per)
stats["split_eval_idx"] = sorted(eval_set)


# lexical diversity on equal-size samples (fixed seed) so sizes don't bias distinct-n
def distinct(texts, n):
    grams, total = set(), 0
    for t in texts:
        w = re.findall(r"[a-z0-9']+", t.lower())
        g = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
        grams.update(g)
        total += len(g)
    return round(len(grams) / max(total, 1), 4)


lex = {}
for s in SOURCES:
    sub = [rows[r["idx"]] for r in per if r["source"] == s]
    samp = random.Random(7).sample(sub, 250)
    at = [m["content"] for c in samp for m in c if m["role"] == "assistant"]
    lex[s] = {"sample_convs": 250, "distinct1": distinct(at, 1), "distinct2": distinct(at, 2), "distinct3": distinct(at, 3)}
stats["lexical_diversity_assistant_250conv_sample_seed7"] = lex
# opener diversity on equal-size samples (250 conversations per source, seed 7)
opm = {}
for s in SOURCES:
    sub = [r for r in per if r["source"] == s]
    samp = random.Random(7).sample(sub, 250)
    op = collections.Counter(r["opener"] for r in samp)
    opm[s] = {"sample_convs": 250, "distinct_openers": len(op), "entropy_bits": round(entropy(op), 3),
              "top1": op.most_common(1)[0]}
stats["opener_diversity_250conv_sample_seed7"] = opm

# self-reference in assistant turns
ref = {}
for s in SOURCES:
    sub = [rows[r["idx"]] for r in per if r["source"] == s]
    at = [m["content"] for c in sub for m in c if m["role"] == "assistant"]
    ref[s] = {
        "assistant_msgs": len(at),
        "msgs_mentioning_Le_Idiot_Pro": sum("le idiot pro" in a.lower() for a in at),
        "msgs_mentioning_Le_Idiot_any": sum("le idiot" in a.lower() for a in at),
        "msgs_mentioning_Qwen": sum("qwen" in a.lower() for a in at),
        "word_Pro_count": sum(len(re.findall(r"\bPro\b", a)) for a in at),
        "msgs_with_word_Pro": sum(bool(re.search(r"\bPro\b", a)) for a in at),
        "user_msgs_mentioning_Le_Idiot": sum("le idiot" in m["content"].lower() for c in sub for m in c if m["role"] == "user"),
    }
stats["self_reference"] = ref
stats["default_system_prompt_in_template"] = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False).split("<|im_end|>")[0]
(OUT / "data_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))

with (OUT / "data_composition.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["source", "author", "conversations", "single_turn", "multi_turn", "multi_turn_share", "user_turns",
                "assistant_turns", "conv_tokens_total", "supervised_tokens_total", "mean_first_reply_tokens",
                "median_first_reply_tokens", "eval_split_convs"])
    author = {"original": "Le Idiot v1 hand-written set (scripts/build_dataset.py)", "opus": "Claude Opus 5.5",
              "neon": "Gemini 4 Neon"}
    for s in SOURCES:
        x = stats[s]
        w.writerow([s, author[s], x["conversations"], x["conversations"] - x["multi_turn"], x["multi_turn"],
                    x["multi_turn_share"], x["user_turns_total"], x["assistant_turns_total"], x["conv_tokens"]["sum"],
                    x["supervised_tokens"]["sum"], x["first_reply_tokens"]["mean"], x["first_reply_tokens"]["median"],
                    x["split"].get("eval", 0)])

with (OUT / "data_openers.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["source", "rank", "opener", "count", "share"])
    for s in SOURCES:
        op = collections.Counter(r["opener"] for r in per if r["source"] == s)
        for k, (o, c) in enumerate(op.most_common(15), 1):
            w.writerow([s, k, o, c, round(c / stats[s]["conversations"], 4)])

with (OUT / "data_topics.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["source", "topic", "count", "share"])
    for s in SOURCES:
        for t, c in stats[s]["topics"].items():
            w.writerow([s, t, c, round(c / stats[s]["conversations"], 4)])

# ---------- overlap checks ----------
def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def shingles(s, n=3):
    w = norm(s).split()
    return {tuple(w[i:i + n]) for i in range(max(1, len(w) - n + 1))} if w else set()


def jacc(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


firsts = [norm(r["first_user"]) for r in per]
dup_first = collections.defaultdict(list)
no_alnum = []
for r, nq in zip(per, firsts):
    if not nq:  # emoji / punctuation-only prompts all normalize to "" -> reported separately
        no_alnum.append((r["idx"], r["source"], split[r["idx"]], r["first_user"]))
        continue
    dup_first[nq].append((r["idx"], r["source"]))
dup_groups = [v for v in dup_first.values() if len(v) > 1]
asst_all = collections.defaultdict(list)
for i, c in enumerate(rows):
    for m in c:
        if m["role"] == "assistant":
            asst_all[norm(m["content"])].append(i)
sh = [shingles(r["first_user"], 2) for r in per]
near = []
for i in range(len(per)):
    for j in range(i + 1, len(per)):
        if firsts[i] != firsts[j] and len(firsts[i].split()) >= 3:
            jv = jacc(sh[i], sh[j])
            if jv >= 0.6:
                near.append({"a": i, "b": j, "src_a": per[i]["source"], "src_b": per[j]["source"], "jaccard_word2": round(jv, 3),
                             "q_a": per[i]["first_user"], "q_b": per[j]["first_user"]})

# leakage between the 5% eval split and train split (same/near-same first user prompt)
leak = [g for g in dup_groups if len({split[i] for i, _ in g}) > 1]
near_leak = [n for n in near if split[n["a"]] != split[n["b"]]]

# eval-time prompts vs training prompts
src_text = TRAIN.read_text()
ns = {}
exec(compile(re.search(r"COMPARE_PROMPTS: list\[dict\] = \[.*?\n\]\n", src_text, re.S).group(0).replace(": list[dict]", ""), "x", "exec"), ns)
exec(compile(re.search(r"SMOKE_TEST_PROMPTS: list\[str\] = \[.*?\n\]\n", src_text, re.S).group(0).replace(": list[str]", ""), "x", "exec"), ns)
probe = [("compare", t) for p in ns["COMPARE_PROMPTS"] for t in p["turns"]] + [("smoke", t) for t in ns["SMOKE_TEST_PROMPTS"]]
h2h = OUT / "h2h_prompts.json"
if h2h.exists():
    probe += [("h2h", t) for p in json.loads(h2h.read_text()) for t in p["turns"]]
user_all = [(i, m["content"]) for i, c in enumerate(rows) for m in c if m["role"] == "user"]
user_sh = [(i, u, shingles(u, 2), norm(u)) for i, u in user_all]
probe_hits = []
for kind, p in probe:
    ps, pn = shingles(p, 2), norm(p)
    # exact = same normalized text, or identical raw text when normalization is empty (emoji/punctuation)
    best = max(((1.0 if (pn == n2 and (pn or p.strip() == u.strip())) else jacc(ps, s2) if pn and n2 else 0.0), i, u)
               for i, u, s2, n2 in user_sh)
    probe_hits.append({"kind": kind, "prompt": p, "best_jaccard_word2": round(best[0], 3), "exact": best[0] == 1.0,
                       "train_conv_idx": best[1], "train_source": src[best[1]], "train_split": split[best[1]],
                       "closest_train_user_msg": best[2]})

overlap = {
    "exact_duplicate_conversations": len(rows) - len({key(m) for m in rows}),
    "opus_neon_shared_conversations": len(opus & neon),
    "duplicate_first_user_prompt_groups": len(dup_groups),
    "duplicate_first_user_prompt_groups_detail": [[(i, s, per[i]["first_user"]) for i, s in g] for g in dup_groups],
    "duplicate_first_user_prompt_cross_source_groups": sum(len({s for _, s in g}) > 1 for g in dup_groups),
    "first_prompts_without_alphanumerics": no_alnum,
    "duplicate_assistant_messages_detail": [[i for i in v] for k, v in asst_all.items() if len(v) > 1],
    "duplicate_assistant_messages": sum(len(v) - 1 for v in asst_all.values() if len(v) > 1),
    "near_duplicate_first_prompt_pairs_jaccard_ge_0.6": near,
    "train_eval_split_leaks_exact_first_prompt": [[(i, s, split[i]) for i, s in g] for g in leak],
    "train_eval_split_leaks_near_first_prompt": near_leak,
    "eval_prompts_vs_training_user_msgs": probe_hits,
    "method": "normalize = lowercase alnum tokens; near-dup = word-bigram Jaccard >= 0.6 on first user message (>=3 words); "
              "probe check = max word-bigram Jaccard of each evaluation prompt against every training user message.",
}
(OUT / "data_overlap.json").write_text(json.dumps(overlap, indent=2, ensure_ascii=False))

# ---------- examples: 4 per source (3 single-turn + 1 multi-turn), fixed seed ----------
ex = []
r0 = random.Random(2026)
for s in SOURCES:
    singles = [r["idx"] for r in per if r["source"] == s and not r["multi_turn"] and r["first_reply_tokens"] <= 80]
    multis = [r["idx"] for r in per if r["source"] == s and r["multi_turn"] and r["conv_tokens"] <= 260]
    pick = r0.sample(singles, 3) + (r0.sample(multis, 1) if multis else r0.sample(singles, 1))
    for i in pick:
        ex.append({"source": s, "idx": i, "topic": per[i]["topic"], "messages": rows[i]})
(OUT / "data_examples.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in ex) + "\n")
print(json.dumps({s: {k: stats[s][k] for k in ("conversations", "multi_turn", "multi_turn_share", "truncated_512")} for s in SOURCES + ["all"]}, indent=1))
