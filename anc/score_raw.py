"""Score the raw self-hosted vLLM run (raw_vllm_run.py) and compare each model's
raw internalization I against its Together-served I. A match means the high/low I
is a property of the public WEIGHTS, not of Together's serving stack — i.e. the
metric strictly identifies W on an inspectable inference path.

Reads runs_raw/*.jsonl + manifest_*.json (pull first with:
  modal volume get moving-boundary-raw /runs_raw ./runs_raw)
Also reads the Together numbers from runs/*.jsonl for the side-by-side."""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "runs_raw"
TOG = HERE / "runs"

# raw label -> together label (same weights, different serving)
PAIRS = {"raw-GPT-OSS-20B": "GPT-OSS-20B", "raw-Qwen2.5-7B": "Qwen2.5-7B-Inst"}


def acc(d: Path, label, cond):
    p = d / f"{label}_{cond}.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return sum(r["pred"] == r["gold"] for r in rows) / len(rows), len(rows)


def I_of(d, label):
    f, a = acc(d, label, "full"), acc(d, label, "ablated")
    if not f or not a:
        return None
    return f[0], a[0], (a[0] / f[0] if f[0] else float("nan"))


print(f"{'model':18s} {'stack':10s} {'acc_full':>9s} {'acc_abl':>9s} {'I':>6s}   revision")
print("-" * 78)
for raw_label, tog_label in PAIRS.items():
    man = RAW / f"manifest_{raw_label}.json"
    rev = json.loads(man.read_text())["revision_sha"][:12] if man.exists() else "(pull volume)"
    r = I_of(RAW, raw_label)
    t = I_of(TOG, tog_label)
    if r:
        print(f"{tog_label:18s} {'raw vLLM':10s} {r[0]:9.3f} {r[1]:9.3f} {r[2]:6.2f}   {rev}")
    else:
        print(f"{tog_label:18s} {'raw vLLM':10s}   (no raw results yet — run raw_vllm_run.py)")
    if t:
        print(f"{'':18s} {'Together':10s} {t[0]:9.3f} {t[1]:9.3f} {t[2]:6.2f}")
    if r and t:
        dI = abs(r[2] - t[2])
        verdict = "MATCH -> identifies W" if dI <= 0.10 else f"DIVERGES by {dI:.2f}"
        print(f"{'':18s} -> raw vs Together I: {verdict}")
    print()
