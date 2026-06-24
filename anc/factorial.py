"""2x2 factorial ablation: separate the few-shot-exemplar effect from the
reasoning-instruction/visible-work effect, which the headline FULL-vs-ABLATED
comparison bundles together.

Four conditions, crossing two factors:
  exemplars  in {0-shot, 2-shot CoT}
  reasoning  in {final-only (no visible work), think-step-by-step (visible work)}

  abl    = 0-shot,  final-only            (== the paper's ABLATED)
  z_cot  = 0-shot,  think-step-by-step    (reasoning instruction, no exemplars)
  fs_fin = 2-shot,  final-only            (exemplars, but answer the target with no work)
  full   = 2-shot,  think-step-by-step    (== the paper's FULL)

Contrasts of interest:
  abl -> z_cot   : pure reasoning-instruction effect (no exemplars)
  abl -> fs_fin  : pure exemplar effect (no reasoning instruction)
  abl -> full    : the bundle (what I(B) measured)

Reuses the providers/callers and task suite from run_experiment.py. Resumable:
skips any runs/factorial/<label>_<cond>.jsonl that already exists.
"""
from __future__ import annotations
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import run_experiment as R  # callers, keys, tasks, parsing

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "factorial"; OUT.mkdir(parents=True, exist_ok=True)

# representative subset: hosted small (low I), hosted reasoning (I=1),
# open small (low I), open reasoning (I=1)
SUBSET = [
    ("gpt-4o-mini",    "openai",    "gpt-4o-mini"),
    ("o4-mini",        "openai",    "o4-mini"),
    ("Qwen2.5-7B-Inst","together",  "Qwen/Qwen2.5-7B-Instruct-Turbo"),
    ("GPT-OSS-20B",    "together",  "openai/gpt-oss-20b"),
]

FEWSHOT = R.FEWSHOT  # the two CoT exemplars used by FULL

_FINAL_ONLY = ("Do NOT show any reasoning or working. Reply with ONLY the final "
               "integer on a single line.\n\n")
_THINK = ("Think step by step, then end with a line exactly of the form "
          "'Final answer: N'.\n\n")


def prompt_for(task, cond):
    q = task["question"]
    if cond == "abl":      # 0-shot, final-only
        return "Solve this arithmetic word problem. " + _FINAL_ONLY + q
    if cond == "z_cot":    # 0-shot, visible reasoning
        return "Solve this arithmetic word problem. " + _THINK + q
    if cond == "fs_fin":   # 2-shot exemplars, but final-only on the target
        return (FEWSHOT + "Now solve this problem. " + _FINAL_ONLY + q)
    if cond == "full":     # 2-shot exemplars, visible reasoning
        return (FEWSHOT + "Now solve this problem the same way. " + _THINK + q)
    raise ValueError(cond)


_VISIBLE = {"z_cot", "full"}  # parse 'Final answer: N'; else last integer


def one_call(provider, model_id, task, cond, retries=4):
    import time
    prompt = prompt_for(task, cond)
    pcond = "full" if cond in _VISIBLE else "ablated"  # reuse R.parse_answer mode
    for attempt in range(retries):
        try:
            text = R.CALLERS[provider](model_id, prompt)
            return {"id": task["id"], "k": task["k"], "gold": task["answer"],
                    "pred": R.parse_answer(text, pcond), "raw": text[:4000]}
        except Exception as e:  # noqa
            if attempt == retries - 1:
                return {"id": task["id"], "k": task["k"], "gold": task["answer"],
                        "pred": None, "raw": f"ERROR: {e}"}
            time.sleep(2 ** attempt)


def run_model(label, provider, model_id, workers=8):
    for cond in ("abl", "z_cot", "fs_fin", "full"):
        out = OUT / f"{label}_{cond}.jsonl"
        if out.exists():
            print(f"  skip {out.name} (exists)"); continue
        rows = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(one_call, provider, model_id, t, cond): t for t in R.TASKS}
            for f in as_completed(futs):
                rows.append(f.result())
        rows.sort(key=lambda r: r["id"])
        out.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        acc = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
        print(f"  {label:18s} {cond:7s} acc={acc:.3f} -> {out.name}")


def main():
    for label, provider, model_id in SUBSET:
        if not R.have_key(provider):
            print(f"skip {label}: no {provider} key"); continue
        print(f"running {label} ({provider}:{model_id})")
        run_model(label, provider, model_id)
    print("done. Now: python factorial_score.py")


if __name__ == "__main__":
    main()
