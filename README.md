# The Moving Boundary

**Mapping where agentic capabilities live, and how they migrate from harness to weights.**

*Paper:* arXiv:26XX.XXXXX *(link added once announced)* · *Author:* Pawel Kaplanski

---

## What this is

Every generation of AI agents quietly deletes the scaffolding the previous one needed. Two years ago, getting a language model to reason or use a tool meant building elaborate machinery *around* it — sampling many answers and scoring them, or hand-writing loops that watched the model's text for tool commands. Today much of that machinery is gone: newer models do it themselves. The scaffolding didn't fail — it got **absorbed into the model's weights**.

This paper argues those separate success stories ("models can reason now," "models can use tools now") are **one process** — control moving from external machinery into learned model behavior — and offers a way to track it that is **measured, not asserted**.

The core idea is to replace the usual tidy "ladder" of progress with a **map**. For any agent skill — reasoning, tool use, memory, routing, multi-agent coordination — you ask: *where does the decision-making actually live right now?*

- in the **model's weights**,
- in the **app** on your device,
- on the company's **servers** (which you can't see),
- in a **separate trained helper**, or
- **nobody's built it yet.**

…and then — the discipline that holds the whole thing together — you only allow a claim if you have the *kind of evidence that can actually support it*. You can read an app's code and learn what that app does; you cannot read a model's weights that way, and you certainly can't see a company's private servers. Most confident arguments about "where AI is" turn out to be the wrong kind of evidence for the claim being made.

**How it's tested.** To find out whether a skill has truly moved into the weights, take the scaffolding away and see if the skill survives — and, for open models, re-run them on hardware you control so the result can't be a hidden server-side trick. Across 30 models, the headline finding is that this tracks **whether a model was trained to reason, not how big it is**: a 20-billion-parameter reasoning model beats models 3× and 30× larger that weren't.

---

## 📋 The Scorecard

The paper doesn't just describe the present — it makes **dated, falsifiable bets** about what moves next, each with the authors' rough odds and the exact result that would prove it **wrong**. This is the part you can follow along with.

**Bets placed mid-2026 · read the verdict mid-2029** (one is due mid-2028).
Legend: ⬜ open · ✅ held · ❌ failed · 🟡 partial.
"Keeps most of its skill" = survives when the hand-holding is stripped away *and* the open model is re-run on hardware the tester controls.

| # | The bet | By | Odds | ✗ Wrong if… | Status |
|---|---|---|---|---|---|
| **1** | **Memory management moves into the model** — deciding when to summarize, forget, or branch a conversation gets trained in. | 2029 | ~60% | No open model keeps most of that skill once the app's hand-holding is removed. | ⬜ |
| **1′** | *The honest fork:* instead, memory management settles permanently into a **separate trained helper**, not the model. | 2029 | ~40% | Bet 1 comes true. *(1 and 1′ can't both win — the test decides it cleanly.)* | ⬜ |
| **2** | **Choosing which AI to call becomes learned**, not a hand-typed rule, in ≥3 of 5 inspectable products. | 2029 | ~70% | Routing stays a hand-wired rule in ≥4 of 5 audited products. *(A vendor merely claiming it on hidden servers doesn't count.)* | ⬜ |
| **3** | **A real on-device agent appears** — at least one shipped product does its primary thinking on your device, trained to hand off to the cloud. | 2029 | ~50% | Every audited agent keeps all real thinking remote. *(Depends on chips improving.)* | ⬜ |
| **4** | **Tool use moves into the model** — an open model keeps most of its tool-using skill with its ReAct-style hand-holding removed. *(The next clean crossing.)* | 2029 | ~70% | No open model clears the bar — strong tool use still needs an external loop. | ⬜ |
| **5** | **One strong model beats the swarm at equal compute** — on top coding/web benchmarks, single-model systems dominate, and shrinking a multi-agent system to one model at the same budget costs almost nothing. *(The sharp test.)* | 2029 | ~65% | Most top systems genuinely need multiple coordinating agents (collapsing to one loses ≥10 points). | ⬜ |
| **6** | **If swarms persist, AIs invent private codes — but only off-camera.** Where no human reads the channel, agent messages compress into opaque codes; where a human audits, they stay readable. | 2029 | ~25–35% | Messages stay human-readable everywhere under pressure — *or* go opaque even where humans audit. | ⬜ |
| **7** | **Hosted "open" models leak their hidden serving tricks** — comparing hosted endpoints to the same models run raw, at least two differ noticeably from hidden prompts/templates/wrappers. | **2028** | ~55% | Hosted and raw scores agree closely for every model (the serving stack adds nothing). | ⬜ |

> *Fork onto this file to keep your own tally — fill in Status as results land.*

### Two futures this scorecard is really measuring

- **Inward world (no swarm):** bets **1, 2, 4** — skills keep getting absorbed into a few big models; the surrounding machinery shrinks to plumbing.
- **Swarm world:** bets **3, 5, 6** — privacy, latency, offline use, and sovereignty win, and a genuine society of models emerges.

**Bet 5 is the hinge.** If a single model keeps matching the crowd at equal compute, coordination isn't worth its overhead and the boundary runs all the way inward.

And the elegant part: a failure of **3, 5, and the multi-agent half of 6** *while* **1, 2, and 4** all hold would **not** refute the paper — it would be a *measurement*, marking the exact point where intelligence stopped migrating inward and the harness became permanent.

---

## What's in this repository

| Path | Contents |
|---|---|
| `paper.pdf` / `paper.tex` | the paper |
| `anc/` | reproducibility supplement — task generator, prompts, the provider-agnostic harness, scorers, and **raw per-item model outputs** for all 30 models (plus the self-hosted vLLM runs with model-revision manifests) |
| `SCORECARD.md` | the full, detailed prediction tracker |

**Reproduce the headline result** (no API calls needed — raw outputs are included):

```bash
pip install numpy matplotlib
python anc/score.py        # -> results.csv + the internalization figure
```

To re-query models yourself, add your own API keys (see `anc/_env.py`) and run `anc/run_experiment.py`. The source audit of §4 is reproducible from the public `@anthropic-ai/claude-code` npm package — `npm pack`, then `grep` for the quoted tokens (Appendix A).

---

## Citation

```bibtex
@misc{kaplanski2026movingboundary,
  title  = {The Moving Boundary: Mapping Where Agentic Capabilities Live,
            and How They Migrate from Harness to Weights},
  author = {Kaplanski, Pawel},
  year   = {2026},
  eprint = {26XX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI}
}
```

*License: the paper is distributed under the arXiv.org perpetual, non-exclusive license; code in `anc/` is provided for reproducibility.*
