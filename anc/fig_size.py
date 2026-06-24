"""Size + time view of measured internalization: x = total parameters (log),
y = I(reasoning), point COLOR = release date, and older->newer arrows trace each
model family's lineage. ONLY open-weight models appear: closed/hosted models
(OpenAI, Anthropic, MiniMax) publish no parameter counts. The open set shows I
is not monotonic in size (a 21B and a 9B model reach I=1 while 70B/235B/671B do
not), while the colour/arrows show the high-I points are the *recent* ones.
Reads results.csv (written by score.py).

PARAM_B = total params in billions (web-verified; MoE active in comments).
DATE    = release "YYYY-MM" (web-verified, same as fig_timeline.py).
"""
from __future__ import annotations
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

PARAM_B = {
    "Qwen2.5-7B-Inst":     7,      # dense
    "Llama-3-8B-Lite":     8,      # dense
    "Gemma-3N-E4B":        8.4,    # 8.4B total, ~4B effective/active
    "Qwen3.5-9B":          9,      # dense
    "GPT-OSS-20B":         21,     # MoE, 3.6B active
    "Llama-3.3-70B-Inst":  70,     # dense
    "GPT-OSS-120B":        117,    # MoE, 5.1B active
    "Qwen3-235B-Inst":     235,    # MoE, 22B active
    "Qwen3.5-397B":        397,    # MoE, 17B active
    "Cogito-671B":         671,    # MoE
    "DeepSeek-V4-Pro":     1600,   # MoE, 49B active (1.6T total)
    "RNJ-1":               8.3,    # dense
    "LFM2-24B":            24,     # MoE, 2.3B active
    "Gemma-4-31B":         31,     # dense
    "GLM-5":               744,    # MoE, 44B active
    "GLM-5.1":             754,    # MoE, 40B active
    "Nemotron-3-Ultra-550B": 550,  # MoE, 55B active
    "Kimi-K2.6":           1000,   # MoE, 32B active (1T total)
}

DATE = {
    "Llama-3-8B-Lite":    "2024-04", "Qwen2.5-7B-Inst": "2024-09",
    "Llama-3.3-70B-Inst": "2024-12", "Gemma-3N-E4B":    "2025-06",
    "Qwen3-235B-Inst":    "2025-07", "GPT-OSS-20B":     "2025-08",
    "GPT-OSS-120B":       "2025-08", "Cogito-671B":     "2025-11",
    "Qwen3.5-397B":       "2026-02", "Qwen3.5-9B":      "2026-03",
    "DeepSeek-V4-Pro":    "2026-04",
    "RNJ-1":              "2025-12", "LFM2-24B":        "2026-02",
    "GLM-5":              "2026-02", "Gemma-4-31B":     "2026-04",
    "GLM-5.1":            "2026-04", "Kimi-K2.6":       "2026-04",
    "Nemotron-3-Ultra-550B": "2026-06",
}

# model-family lineages; arrows are drawn older -> newer within each
FAMILIES = [
    ["Llama-3-8B-Lite", "Llama-3.3-70B-Inst"],
    ["Qwen2.5-7B-Inst", "Qwen3-235B-Inst", "Qwen3.5-397B", "Qwen3.5-9B"],
    ["GPT-OSS-20B", "GPT-OSS-120B"],  # same date; drawn as a plain link
    ["GLM-5", "GLM-5.1"],
    ["Gemma-3N-E4B", "Gemma-4-31B"],
]


def yearfrac(ym):
    y, m = ym.split("-")
    return int(y) + (int(m) - 0.5) / 12.0


def main():
    rows = list(csv.DictReader((HERE / "results.csv").open(encoding="utf-8")))
    I = {r["model"]: float(r["I"]) for r in rows}
    CI = {r["model"]: (float(r["I_lo"]), float(r["I_hi"])) for r in rows}
    P = {m: (PARAM_B[m], I[m], yearfrac(DATE[m])) for m in PARAM_B if m in I}

    fig, ax = plt.subplots(figsize=(8.8, 5.8))

    # family lineage arrows (older -> newer), drawn under the points
    for fam in FAMILIES:
        seq = sorted([m for m in fam if m in P], key=lambda m: P[m][2])
        for a, b in zip(seq, seq[1:]):
            xa, ya, da = P[a]; xb, yb, db = P[b]
            style = "->" if db > da else "-"   # arrow if a true time order exists
            ax.annotate("", xy=(xb, yb), xytext=(xa, ya),
                        arrowprops=dict(arrowstyle=style, color="0.6", lw=0.9,
                                        alpha=0.7, shrinkA=7, shrinkB=7,
                                        connectionstyle="arc3,rad=0.12"), zorder=2)

    # architecture: dense (circle) vs MoE (diamond); raw-self-hosted-confirmed
    # rows (Appendix C) get a heavy black edge.
    DENSE = {"Llama-3-8B-Lite", "Qwen2.5-7B-Inst", "Qwen3.5-9B",
             "Llama-3.3-70B-Inst", "Gemma-3N-E4B", "Gemma-4-31B", "RNJ-1"}
    RAW = {"GPT-OSS-20B", "Qwen2.5-7B-Inst"}
    import matplotlib as mpl
    norm = mpl.colors.Normalize(vmin=2024.0, vmax=2026.5)
    # paired-bootstrap 95% CIs on I (asymmetric); saturated cells have zero
    # width and draw no visible bar. Neutral grey, drawn under the points.
    for m, (x, y, d) in P.items():
        lo, hi = CI[m]
        ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], fmt="none",
                    ecolor="0.55", elinewidth=0.7, alpha=0.55,
                    capsize=1.5, zorder=2.5)
    for m, (x, y, d) in P.items():
        ax.scatter([x], [y], c=[d], cmap="viridis", norm=norm,
                   s=64 if m in RAW else 56,
                   marker="o" if m in DENSE else "D",
                   edgecolors="black" if m in RAW else "white",
                   linewidths=1.6 if m in RAW else 0.7, zorder=3)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap="viridis"); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, pad=0.015)
    cb.set_label("release date", fontsize=9)
    cb.set_ticks([2024, 2024.5, 2025, 2025.5, 2026, 2026.5])
    cb.set_ticklabels(["2024", "", "2025", "", "2026", ""])

    from adjustText import adjust_text
    texts = [ax.text(P[m][0], P[m][1], m, fontsize=6.2, color="#222", zorder=4)
             for m in P]
    adjust_text(texts, ax=ax, expand=(1.15, 1.5), force_text=(0.4, 0.8),
                arrowprops=dict(arrowstyle="-", color="0.75", lw=0.4,
                                shrinkA=2, shrinkB=2))

    ax.axhline(1.0, ls=":", c="gray", lw=0.8)
    ax.set_xscale("log")
    ticks = [7, 10, 20, 50, 100, 200, 500, 1000, 2000]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t}B" if t < 1000 else f"{t/1000:g}T" for t in ticks])
    ax.set_xlim(5.5, 2200)
    ax.set_ylim(-0.05, 1.18)
    ax.set_xlabel("total parameters (log scale; MoE models at total, not active)")
    ax.set_ylabel(r"$\mathcal{I}$(reasoning) = acc$_{abl}$/acc$_{full}$  (1 = capability in the weights)")
    ax.set_title("Reasoning internalization vs. size and time (open-weight models)")
    ax.grid(axis="x", ls=":", lw=0.4, c="0.85")
    from matplotlib.lines import Line2D
    leg = [Line2D([0], [0], marker="o", ls="", mfc="0.6", mec="0.4", ms=7, label="dense"),
           Line2D([0], [0], marker="D", ls="", mfc="0.6", mec="0.4", ms=6, label="mixture-of-experts (plotted at total params)"),
           Line2D([0], [0], marker="o", ls="", mfc="0.6", mec="black", mew=1.6, ms=7,
                  label="raw self-hosted confirmed (Appendix C); others Together-served")]
    ax.legend(handles=leg, fontsize=7.5, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "fig_size.pdf")
    fig.savefig(HERE / "fig_size.png", dpi=150)
    print(f"wrote fig_size.{{pdf,png}} ({len(P)} open-weight models; colour=date, "
          f"arrows=family lineage older->newer)")


if __name__ == "__main__":
    main()
