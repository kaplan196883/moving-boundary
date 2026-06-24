"""Raw, self-controlled W-identification run.

Re-runs the §4.1 ablation for two representative open-weight models on a
*raw vLLM stack we fully control*: no hosted serving layer, no hidden system
prompt, the tokenizer's own chat template, greedy decoding, so that a high
internalization score I strictly identifies the WEIGHTS register (W), not a
provider's server scaffold (Hs). The two models bracket the range:

  openai/gpt-oss-20b        high I (=1.00 on Together)  -> "20B beats 671B" point
  Qwen/Qwen2.5-7B-Instruct  low  I (=0.12 on Together)  -> control: metric also
                                                            reproduces a LOW value

If the raw I matches the Together I for both, the open-weight result is an
identification of W on an inspectable stack, closing the open-but-hosted
(still W/Hs) confound for these models.

WHAT WE DISCLOSE (written to runs_raw/manifest.json):
  - exact HF model revision (commit sha)
  - vLLM + transformers versions, GPU
  - the rendered chat template (no system message; user turn only)
  - decode settings (greedy: temperature 0, fixed max_tokens, fixed seed)
  - for gpt-oss: the default harmony reasoning channel is left at its built-in
    level; we record the full raw generation and parse the final channel. Note
    gpt-oss reasons in a hidden analysis channel even under the ABLATED "no
    reasoning" instruction — which is the point: the capability is trained in,
    so I=1 survives scaffold removal.

RUN (one-time auth, then run; ~$2-6, ~15-30 min total):
  pip install modal
  modal token new            # opens a browser once
  modal run raw_vllm_run.py

Outputs land in a Modal volume and are also printed; pull them with
  modal volume get moving-boundary-raw /runs_raw ./runs_raw
then score with: python score_raw.py
"""
import json
import modal

app = modal.App("moving-boundary-raw")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm==0.10.1.1",
        "transformers>=4.55,<5",   # vllm 0.10.1.1 needs the 4.x tokenizer API
                                   # (transformers 5.x drops all_special_tokens_extended)
        "huggingface_hub>=0.34",
    )
)
vol = modal.Volume.from_name("moving-boundary-raw", create_if_missing=True)

# ---- identical task suite (same logic + seed 42 as gen_tasks.py) -----------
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


# ---- identical prompts as run_experiment.py --------------------------------
FEWSHOT = (
    'Example A: "A shop starts with 10 boxes. Then 5 more boxes arrive. Then 2 '
    'boxes are removed. How many boxes are there at the end?" '
    "Let's think step by step: start 10; +5 = 15; -2 = 13. Final answer: 13.\n"
    'Example B: "A farm starts with 8 crates. Then the number of crates is '
    'multiplied by 3. Then 4 crates are removed. How many crates are there at '
    'the end?" Let\'s think step by step: start 8; x3 = 24; -4 = 20. Final answer: 20.\n\n'
)


def prompt_for(q, condition):
    if condition == "full":
        return (FEWSHOT + "Now solve this problem the same way. Think step by step, "
                "then end with a line exactly of the form 'Final answer: N'.\n\n" + q)
    return ("Solve this arithmetic word problem. Do NOT show any reasoning or "
            "working. Reply with ONLY the final integer on a single line.\n\n" + q)


import re
INT_RE = re.compile(r"-?\d+")


def parse_answer(text, condition):
    if condition == "full":
        m = re.findall(r"[Ff]inal answer:?\s*(-?\d[\d,]*)", text)
        if m:
            return int(m[-1].replace(",", ""))
    nums = INT_RE.findall(text.replace(",", ""))
    return int(nums[-1]) if nums else None


def _run_one_model(repo: str, label: str, gpu: str):
    """Loaded inside the GPU container."""
    import vllm, transformers, huggingface_hub
    from vllm import LLM, SamplingParams
    from pathlib import Path

    sha = huggingface_hub.HfApi().model_info(repo).sha
    tasks = _gen_tasks()

    llm = LLM(model=repo, dtype="auto", trust_remote_code=True,
              gpu_memory_utilization=0.90, max_model_len=8192, seed=0)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=4096, seed=0)

    # record the exact rendered template for one sample (disclosure)
    sample_render = tok.apply_chat_template(
        [{"role": "user", "content": "<<USER_PROMPT>>"}],
        tokenize=False, add_generation_prompt=True)

    out_dir = Path("/runs_raw"); out_dir.mkdir(exist_ok=True)
    results = {}
    for cond in ("full", "ablated"):
        msgs = [[{"role": "user", "content": prompt_for(t["question"], cond)}]
                for t in tasks]
        outs = llm.chat(msgs, sp, add_generation_prompt=True)
        rows = []
        for t, o in zip(tasks, outs):
            text = o.outputs[0].text or ""
            rows.append({"id": t["id"], "k": t["k"], "gold": t["answer"],
                         "pred": parse_answer(text, cond), "raw": text[:4000]})
        (out_dir / f"{label}_{cond}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        acc = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
        results[cond] = acc
        print(f"  {label} {cond}: acc={acc:.3f}")

    I = results["ablated"] / results["full"] if results["full"] > 0 else float("nan")
    manifest = {
        "label": label, "repo": repo, "revision_sha": sha,
        "vllm": vllm.__version__, "transformers": transformers.__version__,
        "gpu": gpu, "dtype": "auto", "max_model_len": 8192,
        "decode": {"temperature": 0.0, "max_tokens": 4096, "seed": 0, "greedy": True},
        "system_prompt": None,
        "chat_template_render": sample_render,
        "acc_full": results["full"], "acc_ablated": results["ablated"], "I": I,
    }
    (out_dir / f"manifest_{label}.json").write_text(json.dumps(manifest, indent=2),
                                                    encoding="utf-8")
    print(f"  {label} I={I:.3f}  (rev {sha[:12]})")
    return manifest


@app.function(image=image, gpu="A100-40GB", volumes={"/runs_raw": vol}, timeout=60 * 40)
def run_gpt_oss_20b():
    return _run_one_model("openai/gpt-oss-20b", "raw-GPT-OSS-20B", "A100-40GB")


@app.function(image=image, gpu="A100-40GB", volumes={"/runs_raw": vol}, timeout=60 * 40)
def run_qwen25_7b():
    return _run_one_model("Qwen/Qwen2.5-7B-Instruct", "raw-Qwen2.5-7B", "A100-40GB")


@app.local_entrypoint()
def main():
    print("== raw self-hosted W-identification ==")
    m1 = run_gpt_oss_20b.remote()
    m2 = run_qwen25_7b.remote()
    for m in (m1, m2):
        print(f"{m['label']:20s} acc_full={m['acc_full']:.3f} "
              f"acc_abl={m['acc_ablated']:.3f} I={m['I']:.3f} rev={m['revision_sha'][:12]}")
    print("\nPull results:  modal volume get moving-boundary-raw /runs_raw ./runs_raw")
