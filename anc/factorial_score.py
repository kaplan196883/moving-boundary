"""Score the 2x2 factorial (factorial.py). Lays out accuracy under each cell and
the two single-factor contrasts, to separate the few-shot-exemplar effect from
the reasoning-instruction (visible-work) effect that the headline FULL-vs-ABLATED
comparison bundles. Reads runs/factorial/*.jsonl."""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
F = HERE / "runs" / "factorial"
CONDS = ("abl", "z_cot", "fs_fin", "full")
LABELS = ["gpt-4o-mini", "o4-mini", "Qwen2.5-7B-Inst", "GPT-OSS-20B"]


def acc(label, cond):
    p = F / f"{label}_{cond}.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return sum(r["pred"] == r["gold"] for r in rows) / len(rows)


print(f"{'model':18s} {'abl':>6s} {'z_cot':>6s} {'fs_fin':>7s} {'full':>6s}   "
      f"{'Δ(instr)':>9s} {'Δ(exem)':>9s} {'I=abl/full':>11s}")
print("-" * 86)
for lab in LABELS:
    a = {c: acc(lab, c) for c in CONDS}
    if any(v is None for v in a.values()):
        print(f"{lab:18s}  (incomplete)"); continue
    d_instr = a["z_cot"] - a["abl"]     # reasoning instruction, no exemplars
    d_exem = a["fs_fin"] - a["abl"]     # exemplars, no reasoning instruction
    I = a["abl"] / a["full"] if a["full"] else float("nan")
    print(f"{lab:18s} {a['abl']:6.3f} {a['z_cot']:6.3f} {a['fs_fin']:7.3f} {a['full']:6.3f}   "
          f"{d_instr:+9.3f} {d_exem:+9.3f} {I:11.3f}")

print("\nabl    = 0-shot, final-only      (= ABLATED)")
print("z_cot  = 0-shot, think-step       (reasoning instruction, NO exemplars)")
print("fs_fin = 2-shot, final-only       (exemplars, NO reasoning instruction)")
print("full   = 2-shot, think-step       (= FULL)")
print("Δ(instr) = z_cot - abl : effect of the reasoning instruction alone")
print("Δ(exem)  = fs_fin - abl : effect of the few-shot exemplars alone")
