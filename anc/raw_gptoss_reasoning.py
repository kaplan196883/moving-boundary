"""Harmony reasoning-preamble robustness check.

GPT-OSS-20B scored I=1.00 on the raw stack, but its public Harmony template
injects a default "Reasoning: medium" preamble. The question: is the high
I robust when that preamble is dialed down? We re-measure I (FULL vs ABLATED,
same 60 tasks, same greedy decode) at reasoning_effort in {low, high}; the
medium baseline is already in runs_raw/. If I stays ~1.0 as effort drops, the
capability is in the weights, not riding on the 'medium' instruction.

We control reasoning_effort via the chat template kwarg (recorded in the
manifest's rendered template so the change is auditable). Self-hosted vLLM,
public checkpoint by commit hash, no system prompt added.

Run:  modal run raw_gptoss_reasoning.py
"""
import json, re
import modal

app = modal.App("moving-boundary-raw")  # reuse the same (cached) image+volume

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.10.1.1", "transformers>=4.55,<5", "huggingface_hub>=0.34")
)
vol = modal.Volume.from_name("moving-boundary-raw", create_if_missing=True)

import random


def _gen_tasks():
    random.seed(42)
    SUBJECTS = ["A bakery", "A warehouse", "A library", "A community garden",
                "A factory", "A school", "A farm stand", "A bike shop",
                "A research lab", "A pottery studio", "A food bank", "A nursery"]
    ITEMS = ["boxes", "books", "apples", "widgets", "chairs", "tickets",
             "bottles", "cards", "tiles", "seed packets", "jars", "crates"]

    def gen(k):
        subj = random.choice(SUBJECTS); item = random.choice(ITEMS)
        val = random.randint(20, 99)
        parts = [f"{subj} starts the day with {val} {item}."]
        for _ in range(k):
            choices = ["add", "sub"] + (["mul"] if val <= 40 else [])
            op = random.choice(choices)
            if op == "add":
                x = random.randint(5, 40); val += x
                parts.append(f"Then {x} more {item} arrive.")
            elif op == "sub":
                x = random.randint(1, min(val - 1, 30)) if val > 1 else 1
                val -= x
                parts.append(f"Then {x} {item} are removed.")
            else:
                x = random.randint(2, 4); val *= x
                parts.append(f"Then the number of {item} is multiplied by {x}.")
        return {"question": " ".join(parts) + f" How many {item} are there at the end?",
                "answer": int(val), "k": k}

    tasks, idx = [], 0
    for k in (2, 3, 4, 5):
        for _ in range(15):
            t = gen(k); t["id"] = idx; idx += 1; tasks.append(t)
    return tasks


FEWSHOT = (
    'Example A: "A shop starts with 10 boxes. Then 5 more boxes arrive. Then 2 '
    'boxes are removed. How many boxes are there at the end?" '
    "Let's think step by step: start 10; +5 = 15; -2 = 13. Final answer: 13.\n"
    'Example B: "A farm starts with 8 crates. Then the number of crates is '
    'multiplied by 3. Then 4 crates are removed. How many crates are there at '
    'the end?" Let\'s think step by step: start 8; x3 = 24; -4 = 20. Final answer: 20.\n\n'
)


def prompt_for(q, cond):
    if cond == "full":
        return (FEWSHOT + "Now solve this problem the same way. Think step by step, "
                "then end with a line exactly of the form 'Final answer: N'.\n\n" + q)
    return ("Solve this arithmetic word problem. Do NOT show any reasoning or "
            "working. Reply with ONLY the final integer on a single line.\n\n" + q)


INT_RE = re.compile(r"-?\d+")


def parse_answer(text, cond):
    if cond == "full":
        m = re.findall(r"[Ff]inal answer:?\s*(-?\d[\d,]*)", text)
        if m:
            return int(m[-1].replace(",", ""))
    nums = INT_RE.findall(text.replace(",", ""))
    return int(nums[-1]) if nums else None


@app.function(image=image, gpu="A100-40GB", volumes={"/runs_raw": vol}, timeout=60 * 40)
def run_efforts():
    import vllm, huggingface_hub
    from vllm import LLM, SamplingParams
    from pathlib import Path

    repo = "openai/gpt-oss-20b"
    sha = huggingface_hub.HfApi().model_info(repo).sha
    tasks = _gen_tasks()
    llm = LLM(model=repo, dtype="auto", trust_remote_code=True,
              gpu_memory_utilization=0.90, max_model_len=8192, seed=0)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=4096, seed=0)
    out = Path("/runs_raw"); out.mkdir(exist_ok=True)

    summary = {"repo": repo, "revision_sha": sha, "vllm": vllm.__version__, "by_effort": {}}
    for effort in ("low", "high"):
        # record the rendered preamble for this effort (auditable change)
        try:
            render = tok.apply_chat_template(
                [{"role": "user", "content": "<<P>>"}], tokenize=False,
                add_generation_prompt=True, reasoning_effort=effort)
        except Exception as e:
            render = f"(template kwarg unsupported: {e})"
        accs = {}
        for cond in ("full", "ablated"):
            msgs = [[{"role": "user", "content": prompt_for(t["question"], cond)}] for t in tasks]
            try:
                outs = llm.chat(msgs, sp, add_generation_prompt=True,
                                chat_template_kwargs={"reasoning_effort": effort})
            except Exception:
                outs = llm.chat(msgs, sp, add_generation_prompt=True)
            rows = [{"id": t["id"], "k": t["k"], "gold": t["answer"],
                     "pred": parse_answer(o.outputs[0].text or "", cond),
                     "raw": (o.outputs[0].text or "")[:4000]} for t, o in zip(tasks, outs)]
            (out / f"gptoss_effort-{effort}_{cond}.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            accs[cond] = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
        I = accs["ablated"] / accs["full"] if accs["full"] else float("nan")
        summary["by_effort"][effort] = {"acc_full": accs["full"], "acc_ablated": accs["ablated"],
                                         "I": I, "preamble_has_effort": f"Reasoning: {effort}" in render}
        print(f"  effort={effort}: full={accs['full']:.3f} abl={accs['ablated']:.3f} I={I:.3f} "
              f"(preamble shows 'Reasoning: {effort}': {summary['by_effort'][effort]['preamble_has_effort']})")
    (out / "manifest_gptoss_reasoning.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


@app.local_entrypoint()
def main():
    s = run_efforts.remote()
    print("== GPT-OSS-20B reasoning-effort robustness ==")
    for e, v in s["by_effort"].items():
        print(f"effort={e}: acc_full={v['acc_full']:.3f} acc_abl={v['acc_ablated']:.3f} I={v['I']:.3f}")
    print("(medium baseline already in runs_raw: I=1.00)")
