"""Timeline view of measured internalization: x = model release date,
y = I(reasoning), each point labeled by model. Reads results.csv (written by
score.py). Colors match the main figure: open weights navy, hosted/closed gray.

NOTE ON DATES: the MODEL_DATE table below is the ONLY place dates live. Several
are best-effort estimates (marked '~') and MUST be verified before publication.
Edit the table; the plot regenerates from it.
"""
from __future__ import annotations
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent

# label -> (release "YYYY-MM", approx?). Dates verified from vendor announcements
# / model cards (see paper acknowledgements); approx kept False.
MODEL_DATE = {
    "gpt-3.5-turbo":      ("2023-03", False),   # API release 2023-03-01
    "gpt-4o":             ("2024-05", False),   # 2024-05-13
    "gpt-4o-mini":        ("2024-07", False),   # 2024-07-18
    "gpt-4.1":            ("2025-04", False),   # 2025-04-14
    "o4-mini":            ("2025-04", False),   # 2025-04-16
    "gpt-5.2":            ("2025-12", False),   # 2025-12-11
    "gpt-5.5":            ("2026-04", False),   # 2026-04-23
    "claude-opus-4.1":    ("2025-08", False),   # 2025-08-05
    "claude-haiku-4.5":   ("2025-10", False),   # 2025-10-15
    "claude-sonnet-4.6":  ("2026-02", False),   # 2026-02-17
    "Llama-3-8B-Lite":    ("2024-04", False),   # Llama 3 2024-04-18
    "Llama-3.3-70B-Inst": ("2024-12", False),   # 2024-12-06
    "Qwen2.5-7B-Inst":    ("2024-09", False),   # 2024-09-19
    "Qwen3-235B-Inst":    ("2025-07", False),   # ...-2507 = 2025-07
    "Qwen3.5-9B":         ("2026-03", False),   # 2026-03-02
    "Qwen3.5-397B":       ("2026-02", False),   # 2026-02-16
    "Gemma-3N-E4B":       ("2025-06", False),   # 2025-06-26
    "GPT-OSS-20B":        ("2025-08", False),   # 2025-08-05
    "GPT-OSS-120B":       ("2025-08", False),   # 2025-08-05
    "DeepSeek-V4-Pro":    ("2026-04", False),   # 2026-04-24
    "Cogito-671B":        ("2025-11", False),   # v2.1 2025-11-13
    "MiniMax-M2.7":       ("2026-03", False),   # 2026-03-18
    "MiniMax-M3":         ("2026-06", False),   # 2026-06-01
    "RNJ-1":              ("2025-12", False),   # 2025-12-07
    "LFM2-24B":           ("2026-02", False),   # 2026-02-24
    "GLM-5":              ("2026-02", False),   # 2026-02-11
    "Gemma-4-31B":        ("2026-04", False),   # 2026-04-02
    "GLM-5.1":            ("2026-04", False),   # 2026-04-07
    "Kimi-K2.6":          ("2026-04", False),   # 2026-04-20
    "Nemotron-3-Ultra-550B": ("2026-06", False),  # 2026-06-04
}


def is_open(m):  # same rule as score.py: MiniMax served hosted -> closed
    closed = ("gpt-", "o4-", "claude", "MiniMax")
    return not any(m.startswith(p) for p in closed)


def yearfrac(ym):
    y, m = ym.split("-")
    return int(y) + (int(m) - 0.5) / 12.0


def main():
    rows = list(csv.DictReader((HERE / "results.csv").open(encoding="utf-8")))
    pts = []
    for r in rows:
        m = r["model"]
        if m not in MODEL_DATE:
            print(f"  (no date for {m}, skipped)"); continue
        ym, approx = MODEL_DATE[m]
        pts.append((m, yearfrac(ym), float(r["I"]), is_open(m), approx,
                    float(r["I_lo"]), float(r["I_hi"])))

    col = {True: "#1f3b73", False: "#9aa7b8"}   # open=navy, hosted=gray
    fig, ax = plt.subplots(figsize=(8.6, 6.0))

    # Faint OLS trend on the OPEN-WEIGHT subset only. We fit the open set because
    # there I identifies the weights cleanly (hosted I conflates client+server),
    # and we clip I at 1.0 so the few saturated points do not pull the slope. The
    # line is a correlation guide, NOT a mechanism: release date proxies the
    # spread of reasoning-training, it is not a cause (see the recent LFM2-24B,
    # which sits far below the line). Drawn under the points.
    ow = [(x, min(I, 1.0)) for m, x, I, op, approx, lo, hi in pts if op]
    n = len(ow)
    mx = sum(x for x, _ in ow) / n
    my = sum(y for _, y in ow) / n
    sxx = sum((x - mx) ** 2 for x, _ in ow)
    sxy = sum((x - mx) * (y - my) for x, y in ow)
    syy = sum((y - my) ** 2 for _, y in ow)
    slope = sxy / sxx
    intercept = my - slope * mx
    r2 = (sxy * sxy) / (sxx * syy)
    xa = min(x for x, _ in ow)
    xb = max(x for x, _ in ow)
    x0 = max(xa, -intercept / slope)            # start where the fit reaches 0
    ax.plot([x0, xb], [intercept + slope * x0, intercept + slope * xb],
            ls="--", c=col[True], lw=1.2, alpha=0.5, zorder=1.5)

    # paired-bootstrap 95% CIs on I (asymmetric); saturated cells have zero
    # width and draw no visible bar. Drawn under the points, point-coloured.
    for m, x, I, op, approx, lo, hi in pts:
        ax.errorbar([x], [I], yerr=[[I - lo], [hi - I]], fmt="none",
                    ecolor=col[op], elinewidth=0.7, alpha=0.45,
                    capsize=1.5, zorder=2)
    for m, x, I, op, approx, lo, hi in pts:
        ax.scatter([x], [I], s=42, c=col[op], edgecolors="white",
                   linewidths=0.6, zorder=3, marker="o")
    # collision-free labels with thin leader lines (adjustText)
    from adjustText import adjust_text
    texts = [ax.text(x, I, m, fontsize=6.0, color="#222", zorder=4)
             for m, x, I, op, approx, lo, hi in pts]
    adjust_text(texts, ax=ax,
                expand=(1.15, 1.5), force_text=(0.4, 0.7),
                arrowprops=dict(arrowstyle="-", color="0.6", lw=0.4, shrinkA=2, shrinkB=2))
    ax.axhline(1.0, ls=":", c="gray", lw=0.8)
    ax.set_ylim(-0.05, 1.18)
    ax.set_xlabel("model release date")
    ax.set_ylabel(r"$\mathcal{I}$(reasoning) = acc$_{abl}$/acc$_{full}$  (1 = capability in the weights)")
    ax.set_title("Reasoning internalization over time (non-monotonic in release date)")
    yrs = range(2022, 2028)
    ax.set_xticks(list(yrs)); ax.set_xticklabels([str(y) for y in yrs])
    from matplotlib.lines import Line2D
    ax.legend(handles=[Patch(color=col[True], label="open weights"),
                       Patch(color=col[False], label="closed / hosted-only"),
                       Line2D([0], [0], ls="--", c=col[True], lw=1.2, alpha=0.7,
                              label=rf"open-weight OLS ($R^2={r2:.2f}$)")],
              fontsize=8, loc="lower right", frameon=False)
    ax.grid(axis="x", ls=":", lw=0.4, c="0.85")
    fig.tight_layout()
    fig.savefig(HERE / "fig_timeline.pdf")
    fig.savefig(HERE / "fig_timeline.png", dpi=150)
    print(f"wrote fig_timeline.{{pdf,png}} ({len(pts)} models)")
    n_appx = sum(1 for p in pts if p[4])
    print(f"** {n_appx} dates are estimates (marked *) — verify before publishing **")


if __name__ == "__main__":
    main()
