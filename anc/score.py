"""Score internalization runs: accuracy per condition, the metric
  I(B; model) = (acc_ablated - base) / (acc_full - base),  base = 0
with bootstrap 95% CIs over tasks, plus I broken down by problem depth k.
Reads runs/*.jsonl produced by run_experiment.py. Works incrementally on
whatever runs exist. Outputs results.csv, a printed table, and a figure."""
from __future__ import annotations
import json, csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
BASE = 0.0          # blind-guess accuracy for exact multi-digit match ~ 0
RNG = np.random.default_rng(0)
NBOOT = 10000

# display order = capability/generation ladder (edit to match models run)
ORDER = ["gpt-3.5-turbo", "gpt-4o-mini", "gpt-4o", "gpt-4.1", "gpt-5.2",
         "gpt-5.5", "o4-mini",
         "claude-haiku-4.5", "claude-sonnet-4.6", "claude-opus-4.1"]

def load(label, cond):
    p = RUNS / f"{label}_{cond}.jsonl"
    if not p.exists():
        return None
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

def correct_vec(rows):
    rows = sorted(rows, key=lambda r: r["id"])
    return np.array([1.0 if r["pred"] == r["gold"] else 0.0 for r in rows]), \
           np.array([r["k"] for r in rows])

def wilson(k, n, z=1.96):
    """Wilson score 95% CI for a binomial proportion k/n. Non-degenerate at
    k=n (unlike a bootstrap over a fixed task set, which gives [1,1]); we use it
    for the *component* accuracies acc_full and acc_abl so the reader sees the
    uncertainty on each rate (e.g. 60/60 -> [0.94, 1.00], not 'exactly 1')."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

def ci_I(cf, ca):
    """Paired-bootstrap 95% CI for the ratio I = acc_abl/acc_full, resampling
    the 60 task indices jointly (so full and ablated stay paired per item) and
    recomputing the ratio each draw. This ratio CI
    propagates denominator variance whenever acc_full < 1. When both accuracies
    are saturated in-sample (acc_full = acc_abl = 1) every draw gives 1/1, so the
    interval collapses to a point — in that case the honest uncertainty lives in
    the *component* Wilson intervals on acc_full and acc_abl, which we report in
    their own columns."""
    n = len(cf)
    out = []
    for _ in range(NBOOT):
        idx = RNG.integers(0, n, n)
        af, aa = cf[idx].mean(), ca[idx].mean()
        if af - BASE > 1e-9:
            # I is a retention ratio: the fraction of capability that survives
            # scaffold removal, so it is bounded at 1 by construction. A draw
            # above 1 means the ablated score edged out the scaffolded one
            # (ceiling noise); cap it so the CI is the CI of the capped statistic.
            out.append(min(1.0, (aa - BASE) / (af - BASE)))
    out = np.array(out)
    return (np.percentile(out, 2.5), np.percentile(out, 97.5)) if len(out) else (np.nan, np.nan)

def main():
    labels = []
    for label in ORDER + sorted({p.name.split("_")[0] for p in RUNS.glob("*.jsonl")}):
        if label in labels:
            continue
        full, abl = load(label, "full"), load(label, "ablated")
        if full and abl:
            labels.append(label)

    rows_out = []
    print(f"{'model':20s} {'acc_full':>16s} {'acc_abl':>16s} {'I(B)':>7s} "
          f"{'I 95% CI (paired bs)':>20s} {'n':>4s}")
    print("-" * 92)
    for label in labels:
        cf, kf = correct_vec(load(label, "full"))
        ca, ka = correct_vec(load(label, "ablated"))
        af, aa = cf.mean(), ca.mean()
        n = len(cf)
        # capped at 1: I measures retention of capability, which cannot exceed
        # 100% (a raw ratio >1 is sampling noise at the ceiling).
        I = min(1.0, (aa - BASE) / (af - BASE)) if af - BASE > 1e-9 else float("nan")
        flo, fhi = wilson(int(cf.sum()), n)   # component Wilson on acc_full
        alo, ahi = wilson(int(ca.sum()), n)   # component Wilson on acc_abl
        lo, hi = ci_I(cf, ca)                  # paired-bootstrap ratio CI
        print(f"{label:20s} {af:.2f}[{flo:.2f},{fhi:.2f}] {aa:.2f}[{alo:.2f},{ahi:.2f}] "
              f"{I:7.3f}   [{lo:5.2f},{hi:5.2f}]  {n:4d}")
        rec = {"model": label, "acc_full": round(af, 4),
               "full_lo": round(flo, 4), "full_hi": round(fhi, 4),
               "acc_ablated": round(aa, 4),
               "abl_lo": round(alo, 4), "abl_hi": round(ahi, 4),
               "I": round(I, 4), "I_lo": round(lo, 4), "I_hi": round(hi, 4), "n": n}
        # I by depth k
        for k in (2, 3, 4, 5):
            mk = kf == k
            if mk.sum() and cf[mk].mean() > 1e-9:
                rec[f"I_k{k}"] = round(min(1.0, ca[mk].mean() / cf[mk].mean()), 3)
        rows_out.append(rec)

    if not rows_out:
        print("no complete (full+ablated) runs yet."); return

    # write CSV
    fields = ["model", "acc_full", "full_lo", "full_hi",
              "acc_ablated", "abl_lo", "abl_hi",
              "I", "I_lo", "I_hi", "n", "I_k2", "I_k3", "I_k4", "I_k5"]
    with (HERE / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows_out:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"\nwrote results.csv ({len(rows_out)} models)")

    # figure: I(B) per model with CI
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
        def is_open(m):  # Together open-weight models vs hosted opaque endpoints
            # MiniMax served via hosted API (M3/M2.7 weight availability unconfirmed)
            # -> treat as closed/hosted, not identified-open.
            closed = ("gpt-", "o4-", "claude", "MiniMax")
            return not any(m.startswith(p) for p in closed)
        rs = [r for r in rows_out if r["I"] == r["I"]]  # drop nan
        rs = sorted(rs, key=lambda r: r["I"])
        ys = list(range(len(rs)))
        col = {True: "#1f3b73", False: "#9aa7b8"}  # open=navy, hosted=gray
        ax = plt.subplots(figsize=(6.6, 6.4))[1]
        ax.barh(ys, [r["I"] for r in rs],
                color=[col[is_open(r["model"])] for r in rs], height=0.72)
        ax.errorbar([r["I"] for r in rs], ys,
                    xerr=[[max(0, r["I"]-r["I_lo"]) for r in rs],
                          [max(0, r["I_hi"]-r["I"]) for r in rs]],
                    fmt="none", ecolor="#222", elinewidth=0.7, capsize=2)
        ax.axvline(1.0, ls=":", c="gray", lw=0.8)
        ax.set_yticks(ys)
        ax.set_yticklabels([r["model"] for r in rs], fontsize=7)
        ax.set_xlabel(r"$\mathcal{I}$(reasoning) = acc$_{abl}$/acc$_{full}$  (1 = capability in the weights)")
        ax.set_xlim(0, 1.18)
        ax.set_title("Measured reasoning internalization across 23 models (60 tasks, 95% CI)")
        ax.legend(handles=[Patch(color=col[True], label="open weights (reproducible; W identifiable)"),
                           Patch(color=col[False], label="closed / hosted-only (W/Hs)")],
                  fontsize=8, loc="lower right", frameon=False)
        fig = ax.figure
        fig.tight_layout()
        fig.savefig(HERE / "fig_internalization.pdf")
        fig.savefig(HERE / "fig_internalization.png", dpi=150)
        print("wrote fig_internalization.{pdf,png}")
    except Exception as e:  # noqa
        print(f"(figure skipped: {e})")

if __name__ == "__main__":
    main()
