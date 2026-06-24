"""Internalization experiment harness.

Runs each (model, condition, problem) as an isolated API call, with retries and
bounded concurrency, and saves raw + parsed answers. Provider-agnostic: uses
OPENAI_API_KEY and/or ANTHROPIC_API_KEY from the environment and skips any
provider whose key is absent.

Conditions hold everything fixed except the reasoning scaffold:
  FULL    = 2-shot chain-of-thought exemplars + "think step by step"
  ABLATED = zero-shot, "reply with ONLY the final integer, no reasoning"

Usage (PowerShell):
  $env:OPENAI_API_KEY="sk-..."; python run_experiment.py
  # optional: $env:ANTHROPIC_API_KEY="sk-ant-..." for cross-provider
"""
from __future__ import annotations
import json, os, re, sys, time
import _env  # noqa: F401  (loads API keys from the user's .env into os.environ)
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = json.loads((HERE / "tasks_reasoning.json").read_text(encoding="utf-8"))
RUNS = HERE / "runs"; RUNS.mkdir(exist_ok=True)

# ---- model ladder: (label, provider, api_model_id) ------------------------
# Edit to taste; any without a provider key are skipped automatically.
MODELS = [
    ("gpt-3.5-turbo",     "openai", "gpt-3.5-turbo"),
    ("gpt-4o-mini",       "openai", "gpt-4o-mini"),
    ("gpt-4o",            "openai", "gpt-4o"),
    ("gpt-4.1",           "openai", "gpt-4.1"),
    ("gpt-5.2",           "openai", "gpt-5.2"),
    ("gpt-5.5",           "openai", "gpt-5.5"),
    ("o4-mini",           "openai", "o4-mini"),
    ("claude-haiku-4.5",  "anthropic", "claude-haiku-4-5"),
    ("claude-sonnet-4.6", "anthropic", "claude-sonnet-4-6"),
    ("claude-opus-4.1",   "anthropic", "claude-opus-4-1"),
    # --- open-weight ladder (Together) for W-identification ----------------
    # All open weights (public, reproducible), so I genuinely identifies the
    # weights register here — no hidden-scaffold confound (unlike the hosted
    # frontier endpoints above).
    ("Qwen2.5-7B-Inst",  "together", "Qwen/Qwen2.5-7B-Instruct-Turbo"),
    ("Qwen3.5-9B",       "together", "Qwen/Qwen3.5-9B"),
    ("Llama-3.3-70B-Inst","together", "meta-llama/Llama-3.3-70B-Instruct-Turbo"),
    ("Qwen3-235B-Inst",  "together", "Qwen/Qwen3-235B-A22B-Instruct-2507-tput"),
    ("Qwen3.5-397B",     "together", "Qwen/Qwen3.5-397B-A17B"),
    ("DeepSeek-V4-Pro",  "together", "deepseek-ai/DeepSeek-V4-Pro"),
    ("Gemma-3N-E4B",     "together", "google/gemma-3n-E4B-it"),
    ("Llama-3-8B-Lite",  "together", "meta-llama/Meta-Llama-3-8B-Instruct-Lite"),
    ("GPT-OSS-20B",      "together", "openai/gpt-oss-20b"),
    ("GPT-OSS-120B",     "together", "openai/gpt-oss-120b"),
    ("Cogito-671B",      "together", "deepcogito/cogito-v2-1-671b"),
    # --- second open-weight batch (Together serverless) --------------------
    ("GLM-5.1",              "together", "zai-org/GLM-5.1"),
    ("GLM-5",                "together", "zai-org/GLM-5"),
    ("Kimi-K2.6",            "together", "moonshotai/Kimi-K2.6"),
    ("Nemotron-3-Ultra-550B","together", "nvidia/nemotron-3-ultra-550b-a55b"),
    ("Gemma-4-31B",          "together", "google/gemma-4-31B-it"),
    ("LFM2-24B",             "together", "LiquidAI/LFM2-24B-A2B"),
    ("RNJ-1",                "together", "essentialai/rnj-1-instruct"),
    # --- MiniMax M-series (hosted; open-family reasoning MoE) ---------------
    ("MiniMax-M3",       "minimax", "MiniMax-M3"),
    ("MiniMax-M2.7",     "minimax", "MiniMax-M2.7"),
]

FEWSHOT = (
    'Example A: "A shop starts with 10 boxes. Then 5 more boxes arrive. Then 2 '
    'boxes are removed. How many boxes are there at the end?" '
    "Let's think step by step: start 10; +5 = 15; -2 = 13. Final answer: 13.\n"
    'Example B: "A farm starts with 8 crates. Then the number of crates is '
    'multiplied by 3. Then 4 crates are removed. How many crates are there at '
    'the end?" Let\'s think step by step: start 8; x3 = 24; -4 = 20. Final answer: 20.\n\n'
)

def prompt_for(task: dict, condition: str) -> str:
    q = task["question"]
    if condition == "full":
        return (FEWSHOT + "Now solve this problem the same way. Think step by step, "
                "then end with a line exactly of the form 'Final answer: N'.\n\n" + q)
    # ablated: no scaffold, suppress visible reasoning
    return ("Solve this arithmetic word problem. Do NOT show any reasoning or "
            "working. Reply with ONLY the final integer on a single line.\n\n" + q)

INT_RE = re.compile(r"-?\d+")

def parse_answer(text: str, condition: str):
    """Extract the model's final integer. FULL: prefer 'Final answer: N';
    ABLATED: take the last integer in the (short) reply."""
    if condition == "full":
        m = re.findall(r"[Ff]inal answer:?\s*(-?\d[\d,]*)", text)
        if m:
            return int(m[-1].replace(",", ""))
    nums = INT_RE.findall(text.replace(",", ""))
    return int(nums[-1]) if nums else None

# ---- provider callers ------------------------------------------------------
import warnings, httpx
warnings.filterwarnings("ignore")
# TLS verification is ON by default. Set HTTPX_VERIFY=0 only if you must run
# behind a TLS-intercepting proxy whose certificate Python cannot validate.
_HTTP = httpx.Client(verify=os.environ.get("HTTPX_VERIFY", "1") != "0", timeout=90)
_OAI = _ANT = None

def _oai():
    global _OAI
    if _OAI is None:
        from openai import OpenAI
        _OAI = OpenAI(http_client=_HTTP, max_retries=0)
    return _OAI

def _ant():
    global _ANT
    if _ANT is None:
        import anthropic
        _ANT = anthropic.Anthropic(http_client=_HTTP, max_retries=0)
    return _ANT

_TOG = None
def _tog():
    global _TOG
    if _TOG is None:
        from openai import OpenAI  # Together is OpenAI-compatible
        _TOG = OpenAI(base_url="https://api.together.xyz/v1",
                      api_key=os.environ.get("TOGETHER_API_KEY", ""),
                      http_client=_HTTP, max_retries=0)
    return _TOG

_MMX = None
def _mmx():
    global _MMX
    if _MMX is None:
        from openai import OpenAI  # MiniMax OpenAI-compatible endpoint
        _MMX = OpenAI(base_url="https://api.minimax.io/v1",
                      api_key=os.environ.get("MINIMAX_API_KEY", ""),
                      http_client=_HTTP, max_retries=0)
    return _MMX

def call_minimax(model_id, prompt):
    # M-series are reasoning models; give generous room so the visible/thinking
    # output is not truncated before the final answer.
    r = _mmx().chat.completions.create(
        model=model_id, messages=[{"role": "user", "content": prompt}],
        temperature=0, max_tokens=8192)
    return r.choices[0].message.content or ""

def call_together(model_id, prompt):
    # open-weight models; max_tokens generous so reasoning models (R1, distills)
    # are not truncated before the final answer.
    kw = dict(model=model_id, messages=[{"role": "user", "content": prompt}],
              max_tokens=4096)
    try:
        r = _tog().chat.completions.create(temperature=0, **kw)
    except Exception as e:
        if "temperature" in str(e).lower():
            r = _tog().chat.completions.create(**kw)
        else:
            raise
    return r.choices[0].message.content or ""

def call_openai(model_id, prompt):
    kw = dict(model=model_id, messages=[{"role": "user", "content": prompt}])
    try:
        r = _oai().chat.completions.create(temperature=0, **kw)
    except Exception as e:  # some reasoning models reject temperature
        if "temperature" in str(e).lower():
            r = _oai().chat.completions.create(**kw)
        else:
            raise
    return r.choices[0].message.content or ""

def call_anthropic(model_id, prompt):
    r = _ant().messages.create(
        model=model_id, max_tokens=2048,
        messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")

CALLERS = {"openai": call_openai, "anthropic": call_anthropic,
           "together": call_together, "minimax": call_minimax}
_KEYENV = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
           "together": "TOGETHER_API_KEY", "minimax": "MINIMAX_API_KEY"}

def have_key(provider):
    return bool(os.environ.get(_KEYENV[provider]))

def one_call(provider, model_id, task, condition, retries=4):
    prompt = prompt_for(task, condition)
    for attempt in range(retries):
        try:
            text = CALLERS[provider](model_id, prompt)
            return {"id": task["id"], "k": task["k"], "gold": task["answer"],
                    "pred": parse_answer(text, condition), "raw": text[:4000]}
        except Exception as e:  # noqa
            if attempt == retries - 1:
                return {"id": task["id"], "k": task["k"], "gold": task["answer"],
                        "pred": None, "raw": f"ERROR: {e}"}
            time.sleep(2 ** attempt)

def run_model(label, provider, model_id, conditions=("full", "ablated"), workers=8):
    for cond in conditions:
        out = RUNS / f"{label}_{cond}.jsonl"
        if out.exists():
            print(f"  skip {out.name} (exists)"); continue
        rows = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(one_call, provider, model_id, t, cond): t for t in TASKS}
            for f in as_completed(futs):
                rows.append(f.result())
        rows.sort(key=lambda r: r["id"])
        out.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        acc = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
        print(f"  {label:20s} {cond:8s} acc={acc:.3f}  -> {out.name}")

def main():
    ran = False
    for label, provider, model_id in MODELS:
        if not have_key(provider):
            print(f"skip {label}: no {provider} key"); continue
        print(f"running {label} ({provider}:{model_id})")
        run_model(label, provider, model_id); ran = True
    if not ran:
        sys.exit("No provider keys found in env. Set OPENAI_API_KEY (and/or "
                 "ANTHROPIC_API_KEY) and re-run.")
    print("done. Now: python score.py")

if __name__ == "__main__":
    main()
