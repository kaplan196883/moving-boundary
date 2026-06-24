# Reproducibility supplement: "The Moving Boundary"

This archive reproduces every number in the paper's experiments (§4.1, Tables
2-4, Appendix B, and the raw self-hosted runs of Appendix C). The metric is the
reasoning internalization ratio

    I(B) = acc_ablated / acc_full

measured across 30 models by holding everything fixed except the reasoning
scaffold (FULL = two chain-of-thought exemplars + "think step by step";
ABLATED = zero-shot, final integer only).

## Contents

- `gen_tasks.py`         generates `tasks_reasoning.json` (60 seeded arithmetic
                         word problems, 15 each at depth k = 2..5)
- `tasks_reasoning.json` the 60 task items used in all runs
- `run_experiment.py`    provider-agnostic harness (OpenAI / Anthropic / Together
                         / MiniMax via OpenAI-compatible APIs); resumable
- `_env.py`              loads API keys from a local `.env` (you supply your own)
- `factorial.py`         the 2x2 factorial conditions (exemplars x reasoning
                         instruction; Table 4)
- `score.py`             scores `runs/`, computes I with paired-bootstrap CIs and
                         component Wilson floors, writes `results.csv` and the
                         sorted-bar figure (Figure 1)
- `fig_timeline.py`      the I-vs-release-date scatter (Figure 2); release dates
                         live in one editable table at the top of the file
- `fig_size.py`          the I-vs-parameters scatter (Figure 3, open-weight only;
                         colour = release date, arrows = family lineage); param
                         counts and dates live in editable tables atop the file
- `factorial_score.py`   scores the 2x2 factorial
- `score_raw.py`         compares the raw self-hosted runs against the hosted
                         numbers (Appendix C)
- `raw_vllm_run.py`      raw self-hosted vLLM run for strict W-identification
                         (GPT-OSS-20B, Qwen2.5-7B; Appendix C, Table C1)
- `raw_gptoss_reasoning.py`  Harmony reasoning-effort robustness check
                         (Appendix C, Table C2)
- `runs/`                per-item model outputs (id, k, gold, pred, raw) for
                         every (model, condition)
- `runs_raw/`            raw self-hosted outputs plus manifests recording each
                         model's revision hash, vLLM/transformers versions,
                         rendered chat template, and decode settings
- `results.csv`          scored summary (acc_full, acc_ablated, I, CIs, per-depth I)

## Reproduce

Hosted / Together / MiniMax API runs:

    pip install openai anthropic httpx numpy matplotlib
    # create ./.env with your keys (see _env.py)
    python gen_tasks.py          # regenerates the identical 60 tasks (seed 42)
    python run_experiment.py     # resumable; skips models already in runs/
    python score.py              # -> results.csv + fig_internalization.{pdf,png}
    python factorial.py
    python factorial_score.py

Raw self-hosted W-identification (needs a GPU; the paper used Modal):

    pip install modal
    modal token new
    modal run raw_vllm_run.py
    modal run raw_gptoss_reasoning.py
    python score_raw.py

Scoring is deterministic. The raw per-item outputs already in `runs/` and
`runs_raw/` reproduce every reported figure without re-querying any model.

## Source audit (Appendix A)

The §4.2-4.4 source audit is anchored to strings and runtime behavior in the
publicly-distributed Claude Code client, the npm package
`@anthropic-ai/claude-code@2.1.89`; see Appendix A of the paper. No bundle is
shipped here (it is third-party software); reproduce by

    npm pack @anthropic-ai/claude-code@2.1.89
    tar xzf anthropic-ai-claude-code-2.1.89.tgz
    grep -F tengu_tool_use_success package/cli.js   # etc., per Appendix A

Every cited claim is a grep-recoverable token (event name, env var, error
string) or an observable behavior of the shipped minified bundle. v2.1.89 is
pinned because it ships a single `cli.js` a plain `grep` reads; the current
release (v2.1.175) repackages the client as a per-platform compiled binary, but
every anchor still survives there via `strings`/`grep -a` (paper Appendix A.7).
