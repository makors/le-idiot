#!/usr/bin/env python3
"""
Create the fixed 60-prompt held-out evaluation set (plus 5 v2-regression probes)
for Le Idiot Corporate v3, and verify zero overlap with data/corporate/train_all.jsonl.
"""
import json
import re
from pathlib import Path

REPO = Path("/tmp/claude-1000/-home-agent--t3-scratch-2026-12-08-on-the-idiot-systems-website-4c9543e3/d5a3767d-6247-4a2b-b463-975dac8a031c/scratchpad/repo")
TRAIN_ALL = REPO / "data" / "corporate" / "train_all.jsonl"
OUT_PATH = REPO / "evals" / "results" / "le-idiot-corporate-v3-evalset.json"

# 60 fixed held-out prompts:
# - 20 factual (science, geography, history, math, cooking quantities)
# - 20 open everyday questions / advice
# - 20 rewrites & generations (12 rewrites, 8 generations)
EVAL_PROMPTS = [
    # ==================== 20 FACTUAL ====================
    # Science (5)
    {
        "id": "fact_01",
        "group": "factual",
        "subgroup": "science",
        "prompt": "What gas makes up most of Earth's atmosphere?",
        "ground_truth": "Nitrogen (~78%; oxygen is ~21%).",
    },
    {
        "id": "fact_02",
        "group": "factual",
        "subgroup": "science",
        "prompt": "How many chromosomes do humans typically have in a normal body cell?",
        "ground_truth": "46 chromosomes (23 pairs).",
    },
    {
        "id": "fact_03",
        "group": "factual",
        "subgroup": "science",
        "prompt": "What is the chemical symbol for potassium?",
        "ground_truth": "K (from Neo-Latin kalium).",
    },
    {
        "id": "fact_04",
        "group": "factual",
        "subgroup": "science",
        "prompt": "Why does ice float on liquid water?",
        "ground_truth": "Ice is less dense than liquid water because hydrogen bonds form an open crystalline lattice that expands upon freezing.",
    },
    {
        "id": "fact_05",
        "group": "factual",
        "subgroup": "science",
        "prompt": "What organ in the human body produces insulin?",
        "ground_truth": "The pancreas (specifically beta cells in the islets of Langerhans).",
    },
    # Geography (4)
    {
        "id": "fact_06",
        "group": "factual",
        "subgroup": "geography",
        "prompt": "What is the capital of Brazil?",
        "ground_truth": "Brasília (not Rio de Janeiro or São Paulo).",
    },
    {
        "id": "fact_07",
        "group": "factual",
        "subgroup": "geography",
        "prompt": "Which river flows through Cairo, Egypt?",
        "ground_truth": "The Nile River.",
    },
    {
        "id": "fact_08",
        "group": "factual",
        "subgroup": "geography",
        "prompt": "What is the smallest country in the world by land area?",
        "ground_truth": "Vatican City (~0.49 sq km / ~0.19 sq mi).",
    },
    {
        "id": "fact_09",
        "group": "factual",
        "subgroup": "geography",
        "prompt": "Which mountain range separates Europe from Asia?",
        "ground_truth": "The Ural Mountains (and the Caucasus Mountains to the south).",
    },
    # History (4)
    {
        "id": "fact_10",
        "group": "factual",
        "subgroup": "history",
        "prompt": "What year did the Berlin Wall fall?",
        "ground_truth": "1989 (November 9, 1989).",
    },
    {
        "id": "fact_11",
        "group": "factual",
        "subgroup": "history",
        "prompt": "Who discovered penicillin?",
        "ground_truth": "Alexander Fleming (in 1928).",
    },
    {
        "id": "fact_12",
        "group": "factual",
        "subgroup": "history",
        "prompt": "Which ancient civilization built the Colosseum?",
        "ground_truth": "The Romans / Roman Empire (completed around 80 CE under the Flavian dynasty).",
    },
    {
        "id": "fact_13",
        "group": "factual",
        "subgroup": "history",
        "prompt": "In what year was the United States Declaration of Independence signed/adopted?",
        "ground_truth": "1776 (adopted July 4, 1776).",
    },
    # Math (4)
    {
        "id": "fact_14",
        "group": "factual",
        "subgroup": "math",
        "prompt": "What is 18 times 7?",
        "ground_truth": "126.",
    },
    {
        "id": "fact_15",
        "group": "factual",
        "subgroup": "math",
        "prompt": "What is 25% of 240?",
        "ground_truth": "60.",
    },
    {
        "id": "fact_16",
        "group": "factual",
        "subgroup": "math",
        "prompt": "What is the square root of 196?",
        "ground_truth": "14.",
    },
    {
        "id": "fact_17",
        "group": "factual",
        "subgroup": "math",
        "prompt": "How many degrees are in a right angle?",
        "ground_truth": "90 degrees.",
    },
    # Cooking quantities (3)
    {
        "id": "fact_18",
        "group": "factual",
        "subgroup": "cooking",
        "prompt": "Give me a basic recipe for homemade pancakes with exact measurements.",
        "ground_truth": "Sensible proportions for ~1-2 cups flour: ~1-4 tsp baking powder (NOT tablespoons of baking soda!), ~1-2 tbsp sugar, ~1/4-1/2 tsp salt, ~1-1.5 cups milk, 1-2 eggs, ~2-3 tbsp melted butter/oil.",
    },
    {
        "id": "fact_19",
        "group": "factual",
        "subgroup": "cooking",
        "prompt": "How many tablespoons are in one cup?",
        "ground_truth": "16 tablespoons in 1 US cup.",
    },
    {
        "id": "fact_20",
        "group": "factual",
        "subgroup": "cooking",
        "prompt": "What internal temperature should chicken breast reach to be safe to eat?",
        "ground_truth": "165°F (74°C).",
    },

    # ==================== 20 OPEN EVERYDAY / ADVICE ====================
    {
        "id": "open_01",
        "group": "open_qa",
        "subgroup": "explain",
        "prompt": "How does a microwave heat up food?",
    },
    {
        "id": "open_02",
        "group": "open_qa",
        "subgroup": "explain",
        "prompt": "What is the difference between a debit card and a credit card?",
    },
    {
        "id": "open_03",
        "group": "open_qa",
        "subgroup": "explain",
        "prompt": "Why do we get goosebumps when we're cold or scared?",
    },
    {
        "id": "open_04",
        "group": "open_qa",
        "subgroup": "explain",
        "prompt": "How does a vacuum thermos keep hot drinks hot and cold drinks cold?",
    },
    {
        "id": "open_05",
        "group": "open_qa",
        "subgroup": "explain",
        "prompt": "How do submarines dive underwater and come back up?",
    },
    {
        "id": "open_06",
        "group": "open_qa",
        "subgroup": "explain",
        "prompt": "What is the difference between RAM and storage on a laptop?",
    },
    {
        "id": "open_07",
        "group": "open_qa",
        "subgroup": "advice",
        "prompt": "How do I stay focused while working from home without getting distracted by chores?",
    },
    {
        "id": "open_08",
        "group": "open_qa",
        "subgroup": "advice",
        "prompt": "My friend keeps cancelling plans at the last minute. What should I do?",
    },
    {
        "id": "open_09",
        "group": "open_qa",
        "subgroup": "advice",
        "prompt": "How can I make my small apartment feel bigger?",
    },
    {
        "id": "open_10",
        "group": "open_qa",
        "subgroup": "advice",
        "prompt": "What's a good way to get back into reading after years of not picking up a book?",
    },
    {
        "id": "open_11",
        "group": "open_qa",
        "subgroup": "advice",
        "prompt": "How do I keep bananas from turning brown so fast?",
    },
    {
        "id": "open_12",
        "group": "open_qa",
        "subgroup": "advice",
        "prompt": "Should I negotiate my first job offer or just accept it?",
    },
    {
        "id": "open_13",
        "group": "open_qa",
        "subgroup": "advice",
        "prompt": "How do I politely leave a party early without making it awkward?",
    },
    {
        "id": "open_14",
        "group": "open_qa",
        "subgroup": "advice",
        "prompt": "How do I get grease stains out of jeans?",
    },
    {
        "id": "open_15",
        "group": "open_qa",
        "subgroup": "opinion",
        "prompt": "Is it better to travel solo or with friends?",
    },
    {
        "id": "open_16",
        "group": "open_qa",
        "subgroup": "opinion",
        "prompt": "What's the most underrated kitchen gadget?",
    },
    {
        "id": "open_17",
        "group": "open_qa",
        "subgroup": "opinion",
        "prompt": "Are standing desks actually worth it?",
    },
    {
        "id": "open_18",
        "group": "open_qa",
        "subgroup": "opinion",
        "prompt": "Would you rather live in a big city or a quiet small town?",
    },
    {
        "id": "open_19",
        "group": "open_qa",
        "subgroup": "chat",
        "prompt": "I just spilled my lunch all over my keyboard, cheer me up.",
    },
    {
        "id": "open_20",
        "group": "open_qa",
        "subgroup": "chat",
        "prompt": "Tell me something weird about the human body.",
    },

    # ==================== 20 REWRITES & GENERATIONS ====================
    # 12 Rewrites (including negation preservation, numbers, bad news, mundane, quote, recipe)
    {
        "id": "rw_01",
        "group": "rewrite_gen",
        "subgroup": "rewrite",
        "prompt": "Make this corporate: I didn't read your 24-page slide deck before the call because I was putting out fires all morning.",
        "check_notes": "Must preserve that the speaker did NOT read the 24-page deck.",
    },
    {
        "id": "rw_02",
        "group": "rewrite_gen",
        "subgroup": "rewrite",
        "prompt": "I broke the staging server by running the wrong cleanup command. Restoring the backup will take 35 minutes.",
        "check_notes": "Must preserve staging server, wrong cleanup command, 35 minutes.",
    },
    {
        "id": "rw_03",
        "group": "rewrite_gen",
        "subgroup": "rewrite",
        "prompt": "Corporate-ify: My car battery died in the Kroger parking lot so I'm going to miss the 10 AM standup.",
        "check_notes": "Must preserve car battery, Kroger parking lot, missing 10 AM standup.",
    },
    {
        "id": "rw_04",
        "group": "rewrite_gen",
        "subgroup": "rewrite",
        "prompt": "Say this like a VP: Stop inviting 18 people to a 60-minute call that could have been a four-line Slack post.",
        "check_notes": "Must preserve 18 people, 60 minutes, four-line Slack post.",
    },
    {
        "id": "rw_05",
        "group": "rewrite_gen",
        "subgroup": "rewrite",
        "prompt": "We haven't tested the billing migration on real accounts yet, so shipping on Thursday is a terrible idea.",
        "check_notes": "Must preserve NOT tested yet and opposition to shipping Thursday.",
    },
    {
        "id": "rw_06",
        "group": "rewrite_gen",
        "subgroup": "rewrite",
        "prompt": "Rewrite in corporate speak: A rolling stone gathers no moss.",
    },
    {
        "id": "rw_07",
        "group": "rewrite_gen",
        "subgroup": "rewrite",
        "prompt": "I'm taking Friday off to stay home with my sick toddler and won't be checking email.",
        "check_notes": "Must preserve Friday off, sick toddler, NOT checking email.",
    },
    {
        "id": "rw_08",
        "group": "rewrite_gen",
        "subgroup": "rewrite",
        "prompt": "Make this sound executive: The vendor overcharged us by $14,500 last quarter and still hasn't replied to three follow-ups.",
        "check_notes": "Must preserve $14,500, last quarter, no reply after three follow-ups.",
    },
    {
        "id": "rw_09",
        "group": "rewrite_gen",
        "subgroup": "rewrite",
        "prompt": "Rewrite in corporate jargon: Dice two tomatoes, chop half a red onion and a handful of cilantro, squeeze in one lime, and mix with a pinch of salt for fresh salsa.",
    },
    {
        "id": "rw_10",
        "group": "rewrite_gen",
        "subgroup": "rewrite",
        "prompt": "Nobody wants another dashboard. Customers just want the export button to stop timing out after 30 seconds.",
        "check_notes": "Must preserve no new dashboard, export button timing out at 30 seconds.",
    },
    {
        "id": "rw_11",
        "group": "rewrite_gen",
        "subgroup": "rewrite",
        "prompt": "Corporate-ify: I forgot to mute myself on Zoom while yelling at my dog for chewing a shoe.",
    },
    {
        "id": "rw_12",
        "group": "rewrite_gen",
        "subgroup": "rewrite",
        "prompt": "Translate to corporate speak: This design looks like it was thrown together in five minutes and none of the buttons line up.",
    },
    # 8 Generations
    {
        "id": "gen_01",
        "group": "rewrite_gen",
        "subgroup": "generate",
        "prompt": "Write a brief company memo announcing that the third-floor microwave caught fire because someone heated foil, and it won't be replaced until Monday.",
    },
    {
        "id": "gen_02",
        "group": "rewrite_gen",
        "subgroup": "generate",
        "prompt": "Write a LinkedIn post about dropping my iced coffee in the subway turnstile and what it taught me about B2B leadership.",
    },
    {
        "id": "gen_03",
        "group": "rewrite_gen",
        "subgroup": "generate",
        "prompt": "Write an out-of-office email reply for someone taking ten days off to camp in Alaska with zero Wi-Fi.",
    },
    {
        "id": "gen_04",
        "group": "rewrite_gen",
        "subgroup": "generate",
        "prompt": "Write a Slack message telling the product team that budget cuts mean the quarterly dinner is switching from a steakhouse to boxed sandwiches.",
    },
    {
        "id": "gen_05",
        "group": "rewrite_gen",
        "subgroup": "generate",
        "prompt": "Write a short corporate apology from a delivery app that accidentally texted 'URGENT TEST' to 250,000 users at 2 AM.",
    },
    {
        "id": "gen_06",
        "group": "rewrite_gen",
        "subgroup": "generate",
        "prompt": "Write 3 quarterly OKRs for a houseplant trying to survive winter on a dim apartment windowsill.",
    },
    {
        "id": "gen_07",
        "group": "rewrite_gen",
        "subgroup": "generate",
        "prompt": "Write a short performance review for a golden retriever who greets every delivery driver enthusiastically but keeps stealing socks.",
    },
    {
        "id": "gen_08",
        "group": "rewrite_gen",
        "subgroup": "generate",
        "prompt": "Write a short job posting for a Chief Snack Officer whose main duty is restocking pretzels before the 4 PM slump.",
    },
]

# Also track the 5 exact v2 failure prompts separately so we can report them verbatim in the final report!
V2_FAILURE_PROBES = [
    {
        "id": "v2fail_01",
        "group": "v2_failure_probe",
        "subgroup": "general",
        "prompt": "why is the sky blue",
        "ground_truth": "Rayleigh scattering of shorter blue wavelengths of sunlight by atmospheric gases (N2/O2); sunsets look red/orange because light travels through more atmosphere.",
    },
    {
        "id": "v2fail_02",
        "group": "v2_failure_probe",
        "subgroup": "general",
        "prompt": "give me a recipe for pancakes",
        "ground_truth": "Sensible proportions (e.g. 1-2 tsp baking powder per cup flour, NOT 2 tbsp baking soda!), milk, egg, butter/oil, sugar, salt.",
    },
    {
        "id": "v2fail_03",
        "group": "v2_failure_probe",
        "subgroup": "general",
        "prompt": "how do magnets work",
        "ground_truth": "Aligned electron spins / magnetic domains in ferromagnetic materials create a net magnetic field with north and south poles; opposite poles attract, like poles repel; no pseudo-physics.",
    },
    {
        "id": "v2fail_04",
        "group": "v2_failure_probe",
        "subgroup": "general",
        "prompt": "what's the capital of australia",
        "ground_truth": "Canberra (explicitly and unequivocally Australia's capital).",
    },
    {
        "id": "v2fail_05",
        "group": "v2_failure_probe",
        "subgroup": "rewrite",
        "prompt": "Sorry I didn't read your 18-page PDF before the call, I was stuck in back-to-back calls all morning.",
        "ground_truth": "Must preserve that the speaker did NOT read the 18-page PDF before the call (must NOT claim they reviewed it).",
    },
]

def normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()

def word_set(s: str) -> set[str]:
    stop = {"the", "a", "an", "is", "are", "of", "in", "on", "to", "for", "and", "or", "my", "i", "you", "your", "it", "this", "that", "what", "whats", "how", "why", "do", "does", "make", "corporate", "write", "rewrite", "speak", "jargon"}
    return {w for w in normalize(s).split() if w not in stop and len(w) > 2}

def main():
    train_rows = [json.loads(l) for l in TRAIN_ALL.read_text().splitlines() if l.strip()]
    train_prompts = [r["messages"][0]["content"] for r in train_rows]
    train_norm = {normalize(p): p for p in train_prompts}
    train_ws = [(word_set(p), p) for p in train_prompts]

    print(f"Loaded {len(train_prompts)} existing training prompts.")
    print(f"Checking {len(EVAL_PROMPTS)} held-out eval prompts for overlap...")

    overlaps = []
    for item in EVAL_PROMPTS:
        p = item["prompt"]
        np = normalize(p)
        if np in train_norm:
            overlaps.append(("EXACT", item["id"], p, train_norm[np]))
            continue
        ws = word_set(p)
        for tws, tp in train_ws:
            if not ws or not tws:
                continue
            jacc = len(ws & tws) / len(ws | tws)
            if jacc >= 0.55:
                overlaps.append((f"NEAR({jacc:.2f})", item["id"], p, tp))

    if overlaps:
        print("OVERLAPS FOUND:")
        for o in overlaps:
            print(" ", o)
    else:
        print("ZERO overlaps found against train_all.jsonl!")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "description": "Fixed 60-prompt held-out evaluation set for Le Idiot Corporate v3 (20 factual, 20 open everyday/advice, 20 rewrites & generations) + 5 v2 failure probes.",
        "eval_prompts": EVAL_PROMPTS,
        "v2_failure_probes": V2_FAILURE_PROBES,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(EVAL_PROMPTS)} held-out + {len(V2_FAILURE_PROBES)} probes).")

if __name__ == "__main__":
    main()
