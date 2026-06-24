# The Moving Boundary — Prediction Scorecard

A standalone tracker for the dated, falsifiable predictions in *"The Moving Boundary: Mapping Where Agentic Capabilities Live, and How They Migrate from Harness to Weights"* (arXiv `submit/7713326`, §5).

- **Bets placed:** mid-2026.
- **Verdict read:** **mid-2029** — except Bet 7, due **mid-2028**.
- **Confidence:** the authors' own subjective odds (not a frequency).
- **How to read the key threshold ("keeps ≥75%"):** a skill counts as *internalized into the weights* if a model keeps ≥75% of its ability when the scaffolding (worked examples, "think step by step," control prompts) is stripped away **and** the model is re-run on a raw, self-hosted stack the evaluator controls — so the result can't be a hidden serving-stack trick. This is the paper's internalization metric 𝓘 = min(1, acc_ablated / acc_full), with 0.75 = "≥75% retained."
- **Evidence rule:** a claim only counts if it's backed by evidence its register admits. A vendor *asserting* something on closed servers does **not** count; an auditable client, a benchmark artifact, or a raw open-weight re-run does.

To use this file: fill in **Status** (`☐` open / `✅` held / `❌` failed / `◐` partial), the **Resolved** date, and a one-line **Evidence** note as each result comes in.

---

## Scorecard

### 1 — Memory management moves into the model
The decision of *when to summarize, forget, or branch* a long conversation gets trained into the weights, not left to the surrounding software.
- **Confidence:** ~60%
- **✗ Wrong if:** no open model, run raw, keeps ≥75% of its memory-management skill once the app/server hand-holding is ablated — it stays a job for the harness or a separate controller.
- **Status:** ☐ &nbsp; **Resolved:** ____ &nbsp; **Evidence:** ____

### 1′ — Registered alternative (the honest fork)
Instead, memory management settles **permanently into a separate trained helper** (a learned controller / server-side policy), *not* the base model.
- **Confidence:** ~40% (the complement of Bet 1)
- **✗ Wrong if:** Bet 1 comes true. *1 and 1′ are mutually exclusive on one measurement — the experiment decides it cleanly whichever way it lands.*
- **Status:** ☐ &nbsp; **Resolved:** ____ &nbsp; **Evidence:** ____

### 2 — Picking which AI to call becomes learned, not hand-typed
In at least **3 of 5** publicly inspectable agent products, model/agent routing is a *trained* decision (a bandit or classifier counts) rather than a hand-wired rule.
- **Confidence:** ~70% for *some* shipped use · ~45% for *broad* replacement
- **✗ Wrong if:** routing in ≥4 of 5 audited products stays a hand-wired heuristic. *(A vendor merely claiming a learned router on hidden servers does not count.)*
- **Status:** ☐ &nbsp; **Resolved:** ____ &nbsp; **Evidence:** ____

### 3 — A real "edge agent" appears (if hardware holds)
At least one shipped agent does its **primary thinking on-device**, trained to hand off to the cloud — not mere local fallback or small-model routing.
- **Confidence:** ~50% for cross-tier-trained edge control
- **✗ Wrong if:** every audited agent keeps its primary inference fully remote. *(Rides on chips continuing to improve; if miniaturization stalls it fails for reasons outside the framework.)*
- **Status:** ☐ &nbsp; **Resolved:** ____ &nbsp; **Evidence:** ____

### 4 — Tool use moves into the model *(the next clean crossing)*
At least one open model **≤70B** keeps ≥75% of its tool-using skill on a held-out, deterministic tool suite (≥200 tasks) when ReAct-style exemplars and control prompts are removed but the tool schemas and action substrate are preserved — run raw, self-hosted.
- **Confidence:** ~70%
- **✗ Wrong if:** no open model clears ≥75% — strong tool use still requires an external loop or a separate controller.
- **Status:** ☐ &nbsp; **Resolved:** ____ &nbsp; **Evidence:** ____

### 5 — One strong model beats the swarm at equal compute *(the sharp test)*
On the major public coding/web-agent benchmarks, **≥4 of the top 5** reproducible systems are a single primary model + plain tools, and ablating a multi-agent system down to one model **at matched token/tool budget** costs **<5 points** on average.
- **Confidence:** ~65%
- **✗ Wrong if:** most top-5 systems genuinely require multi-agent coordination, and matched-compute single-agent ablations lose **≥10 points**.
- **Status:** ☐ &nbsp; **Resolved:** ____ &nbsp; **Evidence:** ____

### 6 — If swarms persist, AIs invent private codes — but only off-camera
Conditioned on multi-agent systems staying relevant: where **no human reads** the channel, agent-to-agent messages compress toward opaque learned codes (beating a natural-language/JSON protocol by ≥10 points at matched compute); where a human must audit, they stay readable. Readability tracks *who's watching*, not capability.
- **Confidence:** ~25% unconditional · ~35% given swarms
- **✗ Wrong if:** inter-agent messages stay natural-language/JSON everywhere under optimization pressure — **or** human-facing links go opaque (with only post-hoc rationalizations) while overseers keep equal control.
- *Interventional test:* train two identical multi-agent systems, one with audited-and-penalized links, one not; if both converge to equally (un)readable protocols, human-distance does no work.
- **Status:** ☐ &nbsp; **Resolved:** ____ &nbsp; **Evidence:** ____

### 7 — Hosted "open" models leak their hidden serving tricks *(due mid-2028)*
Across **≥10** hosted open-weight endpoints compared to the same models run raw, **at least two** differ by **≥0.15** in the internalization score, traceable to chat templates, hidden system prompts, reasoning-token handling, or tool wrappers.
- **Confidence:** ~55%
- **✗ Wrong if:** hosted and raw scores agree **within 0.10** for every model across both capability families (the serving stack adds nothing measurable — which would *strengthen* using hosted-open numbers as weight-level proxies).
- **Status:** ☐ &nbsp; **Resolved:** ____ &nbsp; **Evidence:** ____

---

## What the scorecard is really measuring: two futures

- **Inward world (no swarm):** Bets **1, 2, 4** — skills keep getting absorbed into a few large models; the surrounding machinery shrinks to plumbing.
- **Swarm world:** Bets **3, 5, 6** — distribution pressures (privacy, latency, offline use, sovereignty, cost) win and a genuine society of models emerges.

**Bet 5 is the hinge.** If a single model keeps matching the crowd at equal compute, coordination isn't worth its overhead and the boundary runs all the way inward.

The elegant part: a failure of **3, 5, and the multi-agent half of 6** *while* **1, 2, and 4** all hold is **not a refutation** — it is a measurement. It marks the exact point where intelligence stopped migrating inward and the harness became permanent. Either way, the future fills in the scoreboard.

---

*Tracking doc for arXiv `submit/7713326`. Last reviewed: 2026-06-15. Update the Status/Resolved/Evidence fields as results land; revise confidences only with a dated note explaining why.*
