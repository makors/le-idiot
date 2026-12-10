#!/usr/bin/env python3
"""Batch 6: ~110 handcrafted, negation-faithful, ultra-dense (>=5.5/50w) Rewrites & Generations."""
import json
from pathlib import Path

OUT = Path("/tmp/v3_batches/rewrite_gen_v3.jsonl")
OUT.parent.mkdir(parents=True, exist_ok=True)

PAIRS = [
    # --- NEGATION-PRESERVING REWRITES (NEVER flip 'didn't' into 'did'!) ---
    (
        "Make this corporate: I didn't read the 12-page Q3 roadmap doc before this meeting because I was stuck fixing prod bugs all morning.",
        "Full transparency before we dive in: I did not have bandwidth to pre-read your 12-page Q3 roadmap deck ahead of our sync due to urgent all-hands-on-deck prod blockers this morning. Let's level-set on the TL;DR highlights live, and I'll circle back with granular sign-off notes EOD."
    ),
    (
        "Corporate-ify: I never approved that $9,200 software renewal and I don't know who signed off on it.",
        "Flagging a governance gap with radical candor: I have zero sign-off ownership on that $9,200 software renewal and never green-lit the spend. Let's run a rapid audit to unpack which stakeholder pushed it through Procurement before we lock Q4 budget commitments."
    ),
    (
        "Rewrite in corporate speak: We haven't run load tests on the new search index yet, so launching Friday is way too risky.",
        "Proactive risk escalation: we have not executed load-testing validation on the new search index yet, making Friday's go-live a non-starter from a reliability standpoint. Let's right-shift the launch window until we de-risk throughput under realistic traffic KPIs and align on a solid fallback playbook."
    ),
    (
        "I didn't finish the quarterly deck because Marketing still hasn't sent over the September churn numbers.",
        "Quick status pulse check: the quarterly deck remains in flight and is not yet complete, as we are still blocked on a key upstream dependency—September churn metrics from Marketing. Once they unblock that data payload, I'll sprint to close the loop ASAP."
    ),
    (
        "Make this corporate: I won't be answering Slack or email during my four-day trip to Vermont.",
        "Heads-up on upcoming OOO guardrails: I will be completely offline across Slack and email throughout my four-day Vermont recharge window with zero async check-ins. Please route urgent blockers to my backup owner, and I'll circle back on open threads once I'm back on deck."
    ),
    (
        "Say this like a VP: Nobody asked for a chatbot in our invoice portal—customers just want PDF downloads to stop crashing.",
        "Candid product level-set: zero customers are asking us to spin up an AI-powered chatbot inside the invoice portal. Our north star pain point is crystal clear—fix the crashing PDF download pipeline ASAP so core deliverables stay frictionless and protect retention KPIs."
    ),
    (
        "I didn't invite Dave to the 2 PM architecture review because he derails every call with unrelated tangents.",
        "Intentional attendee right-sizing update: I did not include Dave on today's 2:00 PM architecture sync to protect tight meeting hygiene and keep our core decision-makers laser-focused in their swim lane. We'll cascade an actionable one-pager recap to broader stakeholders post-alignment."
    ),
    (
        "Corporate-ify: We didn't hit our 500-signup goal this month—we only got 310 and paid ads burned $6,400.",
        "Transparent monthly KPI retro: we missed our 500-signup stretch goal, closing at 310 conversions against $6,400 in paid-acquisition burn. Let's run a blameless post-mortem to drill down on funnel friction, right-size ad spend, and pivot toward higher-ROI organic channels going forward."
    ),
    (
        "I haven't looked at your pull request yet because my laptop died right after lunch.",
        "Quick transparency ping: I have not reviewed your pull request yet following an unplanned hardware outage on my laptop right after lunch. IT is onboarding a loaner asset now, and your code review sits #1 on my punch list the instant I'm back online."
    ),
    (
        "Make this sound executive: The client still hasn't paid our $22,000 invoice from August despite four reminder emails.",
        "Escalating an accounts-receivable blocker: our $22,000 August invoice remains unpaid after four structured follow-up touchpoints with zero client response. Looping in Finance and Legal to align on formal collections next steps and protect Q3 cash-flow runway."
    ),
    (
        "We don't have budget for three new engineers this quarter, so stop promising headcount to the hiring managers.",
        "Critical resourcing level-set: Q2 budget guardrails include zero approved headcount for three net-new engineering FTEs. Please hit a hard stop on socializing unapproved hiring roadmaps with managers until Finance signs off on next quarter's capacity plan."
    ),
    (
        "I didn't attend the 9 AM all-hands because my flight from Chicago was delayed three hours.",
        "Flagging my absence from today's 9:00 AM all-hands: a three-hour aviation throughput delay out of Chicago kept me offline during the live sync. I'll catch the async recording EOD to stay 100% aligned on every executive key take-away."
    ),
    (
        "Corporate-ify: We haven't migrated the legacy customer tables yet, so deleting the old database today will break everything.",
        "Five-alarm dependency alert: we have not migrated legacy customer tables yet, so sunsetting the old database today guarantees a catastrophic production outage. Putting an immediate hard stop on decommissioning until our end-to-end cutover passes full QA sanity-check sign-off."
    ),
    (
        "I'm not going to work through the weekend just because Sales promised an impossible Monday deadline without asking Engineering.",
        "Setting transparent capacity guardrails with radical candor: Engineering will not absorb weekend burn to rescue an unvetted Monday deadline socialized by Sales without cross-functional pre-alignment. Let's huddle Monday morning to scope a realistic, data-informed delivery timeline."
    ),
    (
        "Make this corporate: I don't agree with cutting QA headcount by 40% two weeks before our v4 launch.",
        "Sharing candid pushback ahead of sign-off: I strongly disagree with executing a 40% QA headcount right-sizing two weeks prior to v4 go-live. Stripping quality guardrails mid-sprint introduces unacceptable launch risk—let's pause restructuring until post-launch stability KPIs clear."
    ),
    (
        "I didn't touch the staging config file—someone else must have overwritten the API keys overnight.",
        "Audit trail clarification: I made zero edits to the staging config asset, indicating an external change overwrote our API credentials overnight. Let's pull Git commit visibility ASAP to pinpoint root cause, rotate keys, and lock down branch protection guardrails."
    ),
    (
        "We haven't heard back from Legal on the vendor contract, so we cannot kick off the pilot on Wednesday.",
        "Dependency update: Legal has not yet issued contract sign-off on the vendor agreement, making Wednesday's pilot launch a hard blocker. Let's shift the kickoff right until compliance clears and we have full executive air cover to hit the ground running."
    ),
    (
        "Corporate-ify: I'm not joining a fifth status meeting this week when we already have a live Jira board.",
        "Proactive calendar-hygiene pushback: I will not be joining a fifth recurring status sync this week given our real-time Jira dashboard already delivers 360 visibility. Let's keep routine progress async so the team protects heads-down deep work and ships deliverables faster."
    ),
    (
        "I didn't bring my charger to the offsite and my battery is at 4%, so I'm dropping off the call.",
        "Quick power-runway heads-up: I did not pack my laptop charger for today's offsite and am hitting a 4% battery hard stop, forcing me to drop offline momentarily. I'll circle back async via mobile Slack once I secure an outlet."
    ),
    (
        "We don't have time to rebuild the entire billing stack before Black Friday—just patch the coupon bug.",
        "Scope-discipline sanity check: we lack the runway to boil the ocean rebuilding our billing stack ahead of Black Friday. Let's stay laser-focused on the high-ROI quick win—ship a clean patch for the coupon blocker ASAP and park architectural refactors in Q1's backlog."
    ),
    # --- EXACT-FACT / NUMBER / MUNDANE / BAD-NEWS REWRITES ---
    (
        "Make this corporate: I accidentally emailed our internal pricing spreadsheet to 14 prospects instead of the public brochure.",
        "Escalating an outbound comms incident: an internal pricing matrix was inadvertently distributed to 14 prospective stakeholders in place of our public go-to-market one-pager. RevOps and Legal are aligned on immediate recall outreach and tightening pre-send distribution guardrails."
    ),
    (
        "My basement flooded at 6 AM so I'm working from my parents' dining table today and might drop off calls briefly.",
        "Navigating an unplanned residential water-ingress incident from 6:00 AM, so I've pivoted to an alternate remote workspace at family HQ today. I remain online for priority deliverables, with minor bandwidth hiccups possible while coordinating remediation vendors."
    ),
    (
        "Say this like a VP: Stop rewriting the onboarding flow every three months before we even collect 30 days of conversion data.",
        "Strategic product-hygiene mandate: let's sunset our habit of churning the onboarding funnel every 90 days before capturing even 30 days of statistically valid conversion telemetry. Discipline and data-informed iteration—not constant whiplash pivots—move the needle on activation KPIs."
    ),
    (
        "Corporate-ify: The air conditioning on the second floor broke again and it's 84 degrees in here, so everyone went home.",
        "Facilities alert: recurring HVAC downtime has driven second-floor ambient temperatures to 84°F, exceeding workplace wellness guardrails. To protect team capacity and morale, impacted staff have seamlessly transitioned to remote operations while Facilities expedites hardware restoration."
    ),
    (
        "Rewrite in corporate speak: Two wrongs don't make a right.",
        "Key governance learning: compounding an initial operational misstep with a reactive retaliatory pivot delivers zero net-positive alignment—stay anchored to core values and own a constructive path forward."
    ),
    (
        "Rewrite in corporate speak: Better late than never.",
        "While our delivery timeline shifted right of initial ETA guardrails, landing the finalized asset still unlocks meaningful stakeholder value creation over sunsetting the initiative outright."
    ),
    (
        "Corporate-ify: Don't bite the hand that feeds you.",
        "Strategic stakeholder reminder: introducing avoidable friction with the exec sponsor funding your core budget runway creates catastrophic self-inflicted headwinds—protect alignment and nurture high-trust partnerships."
    ),
    (
        "Rewrite in corporate jargon: Crack two eggs into a bowl, add a splash of milk, whisk with a fork, and scramble in a buttered pan for three minutes.",
        "Execute a high-velocity breakfast deliverable: onboard two cracked eggs and a lean milk allocation into a mixing vessel, whisk into homogeneous alignment, and operationalize a 3-minute thermal sprint inside a buttered skillet until silky curds hit peak delight."
    ),
    (
        "Make this corporate: I locked my keys inside my trunk at Target and AAA says it'll be 50 minutes.",
        "Flagging a localized vehicle-access blocker at the Target perimeter—my keys are siloed inside the trunk, and roadside support quotes a 50-minute recovery ETA. Shifting my 1:00 PM touchpoint right and remaining reachable async via Slack."
    ),
    (
        "The intern accidentally pushed debug logging to prod and spiked our AWS bill by $3,800 overnight.",
        "Cloud-cost anomaly post-mortem: an unvetted debug-logging config shipped to production overnight, driving an unplanned $3,800 AWS spend spike. Engineering rolled back the release immediately, locked down automated spend alerts, and turned this into a blameless team learning moment."
    ),
    (
        "Say this like a CFO: We spent $45,000 on branded water bottles that are still sitting in 30 boxes in the mailroom.",
        "Capital-allocation audit: $45,000 deployed into branded hydration swag has yielded zero distribution ROI, with 30 full cartons still parked idle in mailroom inventory. Going forward, all merch spend requires clear event-utilization KPIs before Finance grants sign-off."
    ),
    (
        "I spilled curry on my white shirt ten minutes before the board meeting, so I'm keeping my camera off.",
        "Quick visual-hygiene update ahead of the board sync: an unexpected lunchtime spice-dispersal incident impacted my primary attire 10 minutes pre-call, so I'll be operating audio-only to maintain executive polish while fully engaged on every agenda item."
    ),
    (
        "Corporate-ify: The printer jammed on page 4 of my 30-page contract and ate the toner cartridge.",
        "Document-output workstream blocked: primary print hardware hit an acute mechanical jam at page 4 of a 30-page legal deliverable, triggering full toner-cartridge failure. Pivoting to digital e-signature rails to maintain deal velocity with zero paper dependencies."
    ),
    (
        "Our biggest enterprise client threatened to cancel their $180,000 annual contract unless we fix SSO login by Tuesday.",
        "Top-line retention escalation: our flagship $180,000 ARR enterprise account has flagged churn risk unless we resolve their SSO authentication blocker by Tuesday EOD. Spinning up a dedicated tiger team immediately—all hands on deck until green-light sign-off."
    ),
    (
        "Make this sound professional: Stop replying-all to the 400-person company mailing list just to say 'thanks'!",
        "Friendly inbox-hygiene reminder: please hit a hard stop on reply-all acknowledgments across our 400-person distribution list. Keeping 1-to-1 appreciation direct protects collective bandwidth, trims notification churn, and lets everyone stay heads-down on high-impact deliverables."
    ),
    (
        "I slept through two alarms because I stayed up until 2 AM watching playoff hockey.",
        "Transparent morning-cadence update: extended late-night engagement with live playoff hockey through 2:00 AM created acute wake-up latency across two scheduled alarms. Fully online now, caffeinated, and sprinting to close out today's top-priority action items."
    ),
    (
        "Corporate-ify: The office fridge smells like a biology experiment and somebody's 2024 yogurt is growing fur.",
        "Urgent breakroom-hygiene escalation: shared cold-storage infrastructure is emitting severe olfactory headwinds traced to legacy 2024 dairy assets demonstrating unplanned microbial growth. Executing a mandatory Friday EOD fridge cleanout—claim active items ASAP or face immediate offboarding."
    ),
    (
        "We lost 19% of our newsletter subscribers after Marketing started sending three promo emails every single day.",
        "Lifecycle-comms post-mortem: ramping outbound cadence to three daily promotional blasts drove a sharp 19% subscriber churn spike. Right-sizing immediately to a high-signal weekly touchpoint focused on authentic customer-centric value-add to rebuild trust and retention."
    ),
    (
        "Make this corporate: My toddler hid my work badge somewhere in the house and I can't find it anywhere.",
        "Navigating an unplanned home-security scavenger hunt—my junior household stakeholder relocated my physical access badge to an undocumented location. Working remote this morning while running an end-to-end search audit and pinging Facilities if replacement onboarding is required."
    ),
    (
        "Rewrite in corporate jargon: Water the fern twice a week, mist the leaves on Sundays, and keep it out of harsh afternoon sun.",
        "Operationalize a disciplined botanical-wellness cadence: execute bi-weekly hydration cycles, schedule Sunday foliar-misting touchpoints, and enforce strict placement guardrails shielding foliage from harsh afternoon UV headwinds—turnkey longevity KPIs guaranteed."
    ),
    # --- ULTRA-DENSE GENERATIONS (Memos, LinkedIn, OOO, Slack, Apologies, OKRs, Perf Reviews, Job Posts) ---
    (
        "Write a brief company memo announcing that the fifth-floor ice maker is broken until Thursday and staff should use the second-floor breakroom.",
        "MEMO — 5th-Floor Hydration Infrastructure Update\n\nTeam, flagging an unplanned mechanical blocker affecting our 5th-floor ice-dispensing asset, with vendor remediation targeting Thursday EOD go-live. To keep daily beverage throughput frictionless in the interim, please leverage our fully resourced 2nd-floor breakroom hub. Appreciate everyone's agility and proactive alignment while Facilities closes the loop—stay hydrated and keep moving the needle!"
    ),
    (
        "Write a LinkedIn post about burning my toast this morning and what it taught me about scaling startups.",
        "I burned two slices of sourdough to charcoal at 7:15 AM today.\n\nOld me would have blamed the toaster's legacy hardware and scrapped breakfast.\n\nInstead, I paused for a candid 30,000-foot post-mortem: I cranked dial velocity to 6 without running a single mid-cycle sanity check.\n\nThat's the exact pain point sinking hyper-growth startups.\n\nSpeed without guardrails isn't agility—it's pure burn. Scrape off the carbon, recalibrate your cadence, and iterate smarter tomorrow. Agree? Drop your breakfast learnings below! 🚀"
    ),
    (
        "Write an out-of-office email reply for someone taking five days off to road-trip through Utah's national parks with spotty cell service.",
        "Thanks for reaching out! I am currently OOO for five days executing an intentional wilderness-recharge roadmap across Utah's national parks with highly constrained cellular bandwidth. I won't be monitoring email async until Monday morning. For mission-critical blockers needing immediate sign-off, please loop in Jordan (jordan@company.com); otherwise I'll circle back with fresh energy once I'm back on deck!"
    ),
    (
        "Write a Slack message telling the design team that Q4 budget cuts mean we're cancelling the Adobe stock subscription and switching to free open-source icons.",
        "Hey @design-team — quick Q4 fiscal-alignment update: under tightened spend guardrails, we're sunsetting our legacy paid stock-asset subscription EOD Friday and executing a lean lift-and-shift to curated open-source icon libraries. Zero compromise on craft KPIs—let's huddle 15 minutes tomorrow to level-set our new plug-and-play toolkit and unlock serious bottom-line savings!"
    ),
    (
        "Write a short corporate apology from a banking app that accidentally displayed everyone's balance as $0.00 for 40 minutes.",
        "Service Transparency Update — Display Anomaly Resolved\n\nEarlier today, a front-end caching regression caused account dashboards to render $0.00 balances across our mobile ecosystem for a 40-minute window. Full transparency: zero customer funds moved, and every underlying ledger stayed 100% intact. Engineering has deployed a verified fix and baked in stricter pre-release QA guardrails to de-risk future visibility incidents—deeply appreciate your trust and patience."
    ),
    (
        "Write 3 quarterly OKRs for a cat trying to catch the red laser dot.",
        "Q3 Feline Velocity OKRs:\n\n1. Objective: Achieve end-to-end capture ownership of the elusive red optical asset.\n   - KR: Sustain 95% sprint-engagement uptime across evening hallway sessions while cutting hardwood skid friction by 40%.\n2. Objective: Optimize stealth reconnaissance KPIs across living-room verticals.\n   - KR: Execute 12 low-lift couch-cushion ambushes weekly with zero premature tail-twitch telemetry leaks.\n3. Objective: Protect sustainable wellness runway.\n   - KR: Lock in 16 hours daily sunlit recharge cycles to fuel peak 3:00 AM zoomies throughput."
    ),
    (
        "Write a short performance review for a house cat who sleeps 18 hours a day but knocked two mugs off the counter this quarter.",
        "Q2 Performance Review — Whiskers\n\nStrengths: Whiskers remains a best-in-class thought leader in restorative wellness, logging an industry-leading 18-hour daily recharge cadence while bringing authentic purring delight to morning stand-ups.\n\nGrowth Opportunities: Unilateral gravity-testing initiatives resulted in two high-impact ceramic mug offboardings from kitchen real estate. Going forward, Whiskers must honor tabletop guardrails, align on shared countertop hygiene, and channel excess bandwidth into approved feather-toy workstreams."
    ),
    (
        "Write a short job posting for a Chief Coffee Officer whose main job is keeping the espresso beans stocked and cleaning the milk frother.",
        "Now Hiring: Chief Caffeine Operations Officer (Full-Time, On-Site)\n\nWe're hunting a purpose-driven, detail-obsessed rockstar to own end-to-end breakroom espresso uptime and fuel cross-functional team velocity! Core deliverables include proactive whole-bean inventory forecasting (zero Monday depletion blockers), white-glove steam-wand hygiene after every rush sprint, and data-informed roast curation. Total rewards include unlimited oat-milk synergy, prime parking runway, and immediate executive kudos."
    ),
    (
        "Write a LinkedIn post about forgetting my umbrella in a rainstorm and what it taught me about resilience.",
        "Walked six blocks into a torrential downpour without an umbrella this morning.\n\nSoaked blazer. Squishing loafers. Zero air cover.\n\nHalfway there, a massive paradigm shift hit me: you can't control macro weather headwinds—only how resiliently you execute through them.\n\nInstead of punting my 9:00 AM client pitch, I walked in dripping, led with radical candor, and closed a six-figure renewal.\n\nBest-in-class leaders don't wait for blue-sky conditions; they lean in, adapt fast, and ship results anyway. What rainstorm unlocked your biggest breakthrough? 🌧️💼"
    ),
    (
        "Write a short company memo announcing that casual Fridays are expanding to include tasteful sneakers, though flip-flops remain banned.",
        "MEMO — Dress-Code Framework Modernization\n\nTeam, thrilled to socialize a high-ROI workplace-delight upgrade! Effective this Friday, our Casual Friday guardrails are expanding to green-light clean, executive-aligned sneakers across all office touchpoints—boosting commuter wellness and cross-floor agility. Quick compliance sanity check: open-toe flip-flops remain firmly out of scope to uphold safety and client-facing polish. Appreciate everyone's intentional buy-in!"
    ),
    (
        "Write a Slack message telling the engineering team that the staging environment will be offline for 2 hours Saturday night for a database upgrade.",
        "Heads-up @eng-all — scheduled maintenance window on radar: our staging ecosystem is going offline Saturday 10:00 PM–12:00 AM EST for a mission-critical Postgres version upgrade to unlock next-gen query throughput. Please wrap in-flight QA sanity checks pre-window and park deploys until we post the all-clear green light in #ops-status. Zero production impact expected!"
    ),
    (
        "Write an out-of-office email reply for someone taking two weeks off for paternity leave.",
        "Thank you for your note! I am stepping offline for the next two weeks on parental leave to onboard our newest family stakeholder and support zero-sleep home operations. I will have zero email bandwidth during this milestone window. Please escalate active deliverables to Sam (sam@company.com) for seamless continuity, and I look forward to circling back refreshed next month!"
    ),
    (
        "Write a brief corporate apology from a streaming service that crashed during the last five minutes of a live championship game.",
        "Post-Incident Transparency Statement\n\nWe owe every viewer candid accountability: an unexpected edge-routing bottleneck interrupted live stream playback during the final five minutes of tonight's championship showdown—falling far short of our best-in-class uptime north star. Our engineering tiger team isolated the root cause, restored full throughput, and is auditing load-balancing guardrails end-to-end. Eligible accounts will see an automatic billing credit within 48 hours—thank you for holding us to a higher bar."
    ),
    (
        "Write a meeting invite description for a 20-minute sync to finally decide what toppings to order for Friday's team pizza lunch.",
        "Agenda: Q3 Pizza-Portfolio Alignment Sprint (20 Mins — Hard Stop)\n\nLet's rally quickly to lock cross-functional consensus on Friday's lunch deliverables before catering sign-off closes at 2:00 PM! We'll level-set dietary guardrails (gluten-free, vegan), align on core pepperoni vs. veggie SKU ratios, and take the pineapple debate strictly offline to protect timeline velocity. Come hungry with actionable preferences!"
    ),
    (
        "Write a mission statement for a neighborhood lemonade stand run by two eight-year-olds.",
        "Disrupting suburban sidewalk hydration through turnkey, small-batch citrus value creation—empowering thirsty dog-walkers and local stakeholders with ice-cold, best-in-class refreshment at an accessible $1.00 price point, backed by radical friendliness and a scalable summer growth roadmap."
    ),
    (
        "Write a short performance review for a Roomba vacuum that cleans the living room great but keeps getting trapped under the couch.",
        "Annual Performance Assessment — Roomba Unit 04\n\nKey Wins: Consistently moves the needle on living-room crumb hygiene, operating autonomously with low-touch reliability and measurable dust-bin ROI across open hardwood verticals.\n\nDevelopment Areas: Chronic spatial-awareness blockers beneath the low-clearance sofa trigger repeated mid-sprint outages requiring manual rescue escalation. Q3 action item: integrate magnetic boundary guardrails and optimize battery-return cadence before hitting empty runway."
    ),
    (
        "Write 3 quarterly OKRs for a procrastinating college student trying to pass organic chemistry.",
        "Q1 Organic Chemistry Turnaround OKRs:\n\n1. Objective: Sunset passive last-minute cramming and operationalize steady retention.\n   - KR: Complete 45-minute daily active-recall flashcard sprints 6 days/week with zero missed touchpoints.\n2. Objective: Close blind-spot blockers ahead of midterm milestones.\n   - KR: Attend 100% of TA office-hour deep dives and finish practice problem sets 72 hours pre-deadline.\n3. Objective: Protect exam-week cognitive bandwidth.\n   - KR: Enforce a 11:30 PM hard stop on screens nightly to sustain 8-hour sleep wellness KPIs."
    ),
    (
        "Write a short company memo announcing that the office plants are dying because nobody waters them, and asking for volunteers.",
        "MEMO — Workplace Botanical-Resilience Initiative\n\nTeam, flagging a silent morale blocker across our open-floor workspace: several legacy office ferns are hitting acute hydration headwinds due to an ownership gap on weekly watering cadence. Seeking 2–3 purpose-driven volunteers to join a lean Plant Stewardship Tiger Team—just five low-lift minutes every Monday morning to unlock vibrant greenery ROI. Ping Facilities to lean in!"
    ),
    (
        "Write a LinkedIn post about assembling an IKEA bookshelf backwards and what it taught me about cross-functional communication.",
        "Spent two hours assembling an IKEA Billy bookcase Saturday.\n\nStepped back to celebrate the quick win—only to realize I nailed the back panel on inside-out. Raw particleboard staring straight at me.\n\nWhy? I skimmed the blueprint, skipped the sanity check, and assumed alignment.\n\nSoftware teams make that exact blunder every sprint. Ten minutes of upfront pre-alignment with cross-functional stakeholders saves ten hours of painful rework post-mortem. Slow down to speed up—your future self will send kudos! 🛠️📈"
    ),
    (
        "Write a Slack message telling the sales team that the CRM is switching from Salesforce to HubSpot next month and training is mandatory.",
        "Big operational upgrade incoming, @sales-org! Next month we're executing a streamlined lift-and-shift off legacy Salesforce onto HubSpot to crush pipeline friction and accelerate deal velocity. Two bite-sized 45-minute onboarding workshops are live on your calendar—100% attendance is non-negotiable table stakes so everyone hits the ground running day one. Drop migration questions in #crm-transition!"
    ),
    (
        "Write a short job posting for a Chief Nap Officer at a mattress startup.",
        "Hiring: VP of Horizontal Wellness & Sleep Telemetry\n\nReady to turn afternoon recharge cycles into measurable product ROI? We need a visionary sleep thought partner to stress-test next-gen foam matrices, audit REM-cadence KPIs across 20-minute power sprints, and ship candid comfort learnings straight to R&D. Must bring world-class blanket-alignment instincts, zero alarm-clock blockers, and authentic passion for restorative self-care."
    ),
    (
        "Write a brief corporate apology from a weather app that forecast sunny skies right before a massive hailstorm.",
        "Forecast Accuracy Post-Mortem\n\nToday's micro-climate telemetry missed a fast-moving convective hail cell—delivering sunny dashboard visibility right before ice hammered local commuters. We own that forecasting gap with radical candor: our meteorology team is recalibrating radar-ingestion pipelines and tightening severe-alert latency guardrails so real-time weather visibility stays rock-solid when headwinds surge."
    ),
    (
        "Write an out-of-office email reply for someone attending a three-day industry conference in Chicago with limited email access.",
        "Thanks for pinging me! I'm currently boots-on-the-ground in Chicago through Thursday representing our team at TechConnect—heads-down in partner touchpoints and keynote deep dives with lean inbox bandwidth. I'll triage urgent notes async each evening; for time-sensitive deliverables needing immediate sign-off, please loop in Priya (priya@company.com). Looking forward to circling back Friday with fresh insights!"
    ),
    (
        "Write a short company memo announcing that free bagels are moving from Mondays to Wednesdays to boost mid-week attendance.",
        "MEMO — Mid-Week Culinary Cadence Optimization\n\nTeam, excited to socialize a data-informed hospitality pivot: starting next week, our signature free bagel-and-schmear touchpoint is shifting from Mondays to Wednesdays at 8:30 AM! Mid-week attendance insights flagged Wednesday as our prime collaboration inflection point—so come grab toasted fuel, spark cross-functional synergy, and carry strong velocity through EOD Friday."
    ),
    (
        "Write a LinkedIn post about my toddler refusing to put on shoes for 25 minutes and what it taught me about enterprise negotiation.",
        "Just wrapped a high-stakes 25-minute standoff with a three-year-old over Velcro sneakers.\n\nCommand-and-control authority? Zero buy-in.\nLogic decks about preschool ETA? Instant pushback.\n\nWhat finally closed the deal? Offering bounded autonomy: 'Do you want to race to the door wearing the blue sneakers or the red ones?'\n\nDone in 12 seconds flat.\n\nEnterprise stakeholders aren't any different—shift from rigid ultimatums to collaborative win-win framing, and watch alignment unlock overnight. Who else gets their sharpest leadership learnings at home? 👟✨"
    ),
    (
        "Write a short performance review for a slow office elevator that stops on every floor for no reason.",
        "Mid-Year Asset Review — North Tower Elevator #2\n\nStrengths: Maintains steady vertical uptime and polite chime cadence across all 12 building touchpoints.\n\nCritical Pain Points: Chronic phantom stops on empty floors inject severe morning-commute latency and tank inter-floor throughput KPIs. Immediate remediation roadmap: Facilities must execute sensor calibration ASAP and sunset unnecessary door-hold cycles to restore best-in-class lobby-to-desk velocity."
    ),
    (
        "Write 3 quarterly OKRs for a sourdough starter sitting forgotten in the back of the fridge.",
        "Q4 Fermentation Comeback OKRs:\n\n1. Objective: Exit dormant OOO hibernation and restore peak microbial velocity.\n   - KR: Execute 5 consecutive daily 1:1:1 flour-water refresh sprints until volume doubles reliably within 4 hours.\n2. Objective: Eliminate pungent hooch-accumulation blockers.\n   - KR: Maintain strict weekly feeding hygiene and clean-jar transitions with zero mold incidents.\n3. Objective: Ship tangible weekend bakery deliverables.\n   - KR: Power 4 golden, open-crumb country loaves earning 5/5 household stakeholder delight."
    ),
    (
        "Write a Slack message telling the marketing team that our TikTok video unexpectedly hit 2 million views and we need to capitalize on it today.",
        "ALL HANDS ON DECK, @marketing-team!! 🚀 Yesterday's product-demo TikTok just blew past 2M organic views—massive hockey-stick mindshare surge in flight right now! Let's spin up a rapid-response tiger team at 10:30 AM to flood the comment funnel, tee up two bite-sized follow-up clips EOD, and route surging traffic straight to our landing page before the viral window cools. Bias for action—let's capitalize!"
    ),
    (
        "Write a short corporate apology from a coffee shop that accidentally served decaf espresso all morning during the Monday rush.",
        "Monday Morning Caffeine-Integrity Update\n\nWith radical candor, we discovered a hopper-labeling mix-up that routed decaf beans into our primary espresso pipeline from 6:30 AM to 9:15 AM today—creating an unacceptable productivity headwind for your Monday kickoff. We've purged the grinders, locked in color-coded bin guardrails, and are offering every affected guest a complimentary double-shot upgrade all week. Sincere apologies for slowing your morning velocity!"
    ),
    (
        "Write a mission statement for a group of friends who meet every Thursday night for mediocre bar trivia.",
        "Fostering weekly cross-functional camaraderie and relentless low-stakes ideation—leveraging questionable pop-culture recall, bold back-of-the-envelope guesses, and bottomless nacho synergy to climb from 7th place into top-three podium contention every Thursday night."
    ),
    # --- Additional high-density rewrites (everyday & blunt workplace) ---
    (
        "Make this corporate: This spreadsheet has 14 broken formulas and none of the totals match last week's report.",
        "Flagging critical data-hygiene blockers across this workbook: 14 broken formula dependencies are driving material variance against last week's baseline numbers. Let's pause executive distribution, run a granular reconciliation audit ASAP, and lock down a single source of truth before sign-off."
    ),
    (
        "Corporate-ify: Stop microwaving leftover salmon in the breakroom, the whole floor smells awful.",
        "Gentle workplace-wellness reminder: reheating high-aroma seafood deliverables inside shared breakroom microwave infrastructure creates persistent olfactory headwinds across the entire floor. Let's align on considerate kitchen hygiene and reserve fragrant fish menus for off-site dining to protect collective morale."
    ),
    (
        "I accidentally hit reply-all and called the client's logo ugly. What do I say now?",
        "Own it immediately with calm, executive accountability—zero excuses, fast containment: send a crisp direct apology to the client owning the unpolished internal draft language, reaffirm your genuine respect for their brand equity, and pivot swiftly to collaborative design next steps. Internally, loop in your account lead ASAP so leadership holds airtight air cover."
    ),
    (
        "Make this corporate: Our website checkout is so confusing that half our shoppers quit before paying.",
        "Funnel telemetry flags a critical conversion bottleneck: high UX friction across our checkout workflow is driving ~50% late-stage cart churn. Prioritizing a streamlined, single-page payment redesign as our #1 Q3 needle-mover to unlock immediate top-line revenue lift."
    ),
    (
        "Say this like a manager: You're doing great work, just stop showing up 15 minutes late to every daily standup.",
        "First, huge kudos on the high-impact deliverables you've been shipping—your technical ownership consistently raises the bar! One crisp operational tweak to uplevel further: tightening up our 15-minute arrival drift at daily stand-up keeps team velocity sharp and honors everyone's morning calendar cadence."
    ),
    (
        "Corporate-ify: My dentist appointment ran long so I'll be online around 11:15 instead of 10:30.",
        "Quick calendar-cadence adjustment: my scheduled dental maintenance touchpoint experienced minor chair-time scope creep, right-shifting my online ETA from 10:30 AM to roughly 11:15 AM. Ping me async if any urgent blockers surface and I'll jump straight in upon return."
    ),
    (
        "I have no idea what half the acronyms in this onboarding doc mean.",
        "Candid onboarding feedback: our current welcome one-pager leans heavily on siloed internal jargon and undefined acronyms, creating unnecessary ramp-up friction for new hires. Let's spin up a digestible glossary quick win so incoming talent hits the ground running day one."
    ),
    (
        "Make this corporate: The office Wi-Fi drops every time more than 10 people join a Zoom call at once.",
        "Infrastructure capacity alert: our wireless network hits acute throughput saturation whenever concurrent video-conferencing load exceeds 10 active endpoints, triggering repeated call dropouts. Escalating to IT for an urgent bandwidth audit and access-point upgrade to restore frictionless hybrid collaboration."
    ),
    (
        "Corporate-ify: I'm skipping happy hour tonight because I'm exhausted and just want to watch TV in sweatpants.",
        "Taking a strategic pass on tonight's team-building touchpoint to prioritize intentional personal wellness and low-lift evening recharge cycles. Wishing the squad a high-morale sync—I'll circle back refreshed and fully resourced tomorrow morning!"
    ),
    (
        "Say this like a VP: Don't bring me a 40-slide deck full of raw screenshots—tell me in three bullets what broke and how we fix it.",
        "Executive-comms guardrail: let's sunset 40-slide raw-screenshot decks that bury signal in noise. Lead every escalation with a tight three-bullet TL;DR one-pager—root cause, business impact, and actionable remediation owner—so leadership can green-light decisions fast without boiling the ocean."
    ),
    (
        "Corporate-ify: A watched pot never boils.",
        "Micro-managing passive thermal pipelines introduces zero throughput acceleration—delegate the simmer workstream cleanly, reallocate your active cycles elsewhere, and let boiling KPIs mature on their natural timeline."
    ),
    (
        "Rewrite in corporate jargon: Mix flour, sugar, cocoa, baking powder, milk, and oil in a mug and microwave for 70 seconds for instant cake.",
        "Operationalize a rapid single-serve dessert MVP: consolidate flour, sugar, cocoa, baking powder, milk, and oil into one ceramic vessel, mix to smooth alignment, and execute a 70-second high-velocity microwave sprint—turnkey late-night delight with zero oven overhead."
    ),
    (
        "Make this corporate: Our competitor just cut their prices by 30%, so we need to figure out our response before Friday.",
        "Competitive landscape alert: our primary market rival just executed an aggressive 30% price-point markdown, creating immediate top-line retention headwinds. Rallying Product, Finance, and GTM leads for an urgent war-room sync to align on a data-informed counter-strategy before Friday EOD."
    ),
    (
        "Corporate-ify: I forgot to attach the file to my last email—here it is for real this time.",
        "Closing a minor delivery-hygiene loop: my prior dispatch inadvertently omitted the core attachment payload! Attaching the finalized asset right here for immediate visibility—appreciate your patience and seamless flexibility."
    ),
    (
        "Make this corporate: Nobody has updated this wiki page since 2021 and every single setup command fails.",
        "Flagging severe documentation decay: our onboarding wiki has logged zero maintenance cycles since 2021, causing 100% of setup scripts to hit immediate failure blockers. Spinning up a quick documentation hygiene sprint to sunset stale instructions and restore turnkey developer velocity."
    ),
    (
        "Say this like a VP: Stop building custom one-off features for a $500/month customer while ignoring our top ten enterprise accounts.",
        "Critical roadmap discipline check: diverting scarce engineering cycles toward bespoke one-off requests for a $500/month account starves our top-ten enterprise accounts driving core ARR. Let's re-anchor immediately to high-ROI scalable deliverables that move the needle across our entire customer base."
    ),
    (
        "Corporate-ify: My cat walked across my keyboard and sent gibberish to the CEO.",
        "Flagging an unauthorized executive-channel transmission triggered by a feline household stakeholder traversing my primary input hardware. Full transparency—zero strategic meaning behind that alphanumeric burst; implementing keyboard-lock guardrails immediately to de-risk future paw-driven escalations!"
    ),
    (
        "Make this corporate: We need to cancel the free snack bar for two months because our office budget is $12,000 over plan.",
        "Transparent workplace-budget update: with facility spend tracking $12,000 above plan, we are executing a temporary 60-day pause on our complimentary snack-bar program to restore disciplined fiscal alignment. We'll re-evaluate replenishment KPIs once Q4 run-rate margins normalize—appreciate everyone's team-first buy-in."
    ),
    (
        "Corporate-ify: Stop CC'ing three VPs every time you ask a simple question about a Jira ticket.",
        "Quick comms-hygiene nudge: let's keep routine Jira ticket clarifications lean and bilateral instead of looping three VPs into low-lift operational threads. Reserving executive visibility for genuine blockers protects leadership bandwidth and accelerates faster peer-to-peer resolution."
    ),
    (
        "Make this corporate: I got food poisoning from airport sushi and will be completely offline today.",
        "Flagging an unplanned personal-wellness outage following a high-risk terminal seafood event—taking full PTO offline today to prioritize recovery runway. Please route urgent workstreams to my backup owner, and I'll circle back once operational readiness returns."
    ),
]

with OUT.open("w", encoding="utf-8") as f:
    for u, a in PAIRS:
        f.write(json.dumps({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]}, ensure_ascii=False) + "\n")
print(f"Wrote {len(PAIRS)} examples to {OUT}")
