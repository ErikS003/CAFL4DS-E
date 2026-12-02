"""Summarize and plot the 8-stream cross-stream robustness benchmark (S1–S8, Seed 1)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
TEST_DIR = ROOT / "results/cross_stream_robustness/results/test"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

STREAMS = [
    ("S1", "S1\nShort rep."),
    ("S2", "S2\nShort div."),
    ("S3", "S3\nDay→Night"),
    ("S4", "S4\nNight→Day"),
    ("S5", "S5\nRecurring"),
    ("S6", "S6\nLate shift"),
    ("S7", "S7\n10-blk het."),
    ("S8", "S8\nIndep. nat."),
]

ARMS = [
    ("full_pass", "Full pass (0% rep)", "#64748B"),
    ("r3b", "R3b fixed (16/blk)", "#D97706"),
    ("r4a", "R4-A/B no-health (c=0.75)", "#A33E55"),
    ("r5", "R5 health-guided (c=0.75)", "#00766C"),
]


def load_arm(stream_id: str, arm: str) -> dict:
    d = json.loads((TEST_DIR / stream_id / "seed1" / f"{arm}.json").read_text(encoding="utf-8"))
    last = d["rows"][-1]
    t = d["timing"]
    deploy_s = t["train_s"] + t["reference_s"] + t["score_filter_s"] + t["controller_s"] + (t["health_s"] if arm == "r5" else 0.0)
    return {
        "updates": int(d["updates"]),
        "ft20": 100.0 * d["endpoint_finetune20"]["mean_finetune20"],
        "linear": 100.0 * last["probes"]["mean_linear"],
        "knn": 100.0 * last["probes"]["mean_knn"],
        "cka": float(last["health"]["cka_drift"]),
        "crank": float(last["health"]["centered_rank"]),
        "wall_s": float(t["wall_s"]),
        "train_s": float(t["train_s"]),
        "deploy_s": float(deploy_s),
        "actions": [int(r["updates"]) for r in d["rows"][1:]],
    }


def main() -> None:
    data = {sid: {arm: load_arm(sid, arm) for arm, _, _ in ARMS} for sid, _ in STREAMS}
    frozen = load_arm("S1", "frozen")

    # Print comprehensive 8-stream aggregate statistics
    print("=== 8-STREAM (S1–S8) AGGREGATE SUMMARY (SEED 1) ===")
    print(f"Frozen baseline: FT20={frozen['ft20']:.2f}% | Linear={frozen['linear']:.2f}% | kNN={frozen['knn']:.2f}% | CKA=0.000 | cRank={frozen['crank']:.1f}")
    for arm, label, _ in ARMS:
        upds = [data[s][arm]["updates"] for s, _ in STREAMS]
        ft20s = [data[s][arm]["ft20"] for s, _ in STREAMS]
        lins = [data[s][arm]["linear"] for s, _ in STREAMS]
        knns = [data[s][arm]["knn"] for s, _ in STREAMS]
        ckas = [data[s][arm]["cka"] for s, _ in STREAMS]
        cranks = [data[s][arm]["crank"] for s, _ in STREAMS]
        walls = [data[s][arm]["wall_s"] for s, _ in STREAMS]
        print(
            f"{label:<26} | total_upd={sum(upds):4d} (mean {np.mean(upds):5.1f}) "
            f"| FT20={np.mean(ft20s):.2f}% (min {min(ft20s):.2f}%) "
            f"| Lin={np.mean(lins):.2f}% | kNN={np.mean(knns):.2f}% "
            f"| CKA={np.mean(ckas):.3f} (max {max(ckas):.3f}) "
            f"| cRank={np.mean(cranks):.1f} (min {min(cranks):.1f}) "
            f"| wall={sum(walls)/60:.1f}m"
        )

    # Head-to-head win counts for R5
    print("\n=== R5 HEAD-TO-HEAD WINS OUT OF 8 STREAMS ===")
    for opp, opp_lbl, _ in ARMS[:-1]:
        w_upd = sum(data[s]["r5"]["updates"] < data[s][opp]["updates"] for s, _ in STREAMS)
        w_ft = sum(data[s]["r5"]["ft20"] > data[s][opp]["ft20"] for s, _ in STREAMS)
        w_cka = sum(data[s]["r5"]["cka"] < data[s][opp]["cka"] for s, _ in STREAMS)
        w_cr = sum(data[s]["r5"]["crank"] > data[s][opp]["crank"] for s, _ in STREAMS)
        w_wall = sum(data[s]["r5"]["wall_s"] < data[s][opp]["wall_s"] for s, _ in STREAMS)
        print(f"R5 vs {opp_lbl:<26}: fewer_upd={w_upd}/8 | higher_FT20={w_ft}/8 | lower_CKA={w_cka}/8 | higher_cRank={w_cr}/8 | faster_wall={w_wall}/8")

    # Plot 2x2 publication-grade figure
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 8.8), dpi=220)
    fig.subplots_adjust(hspace=0.38, wspace=0.22, top=0.87, bottom=0.10, left=0.06, right=0.98)
    fig.suptitle(
        "Cross-Stream Robustness Benchmark (S1–S8, Seed 1): Health-Guided Control vs. Uncalibrated & Dev-Tuned Baselines",
        fontsize=12.6,
        fontweight="bold",
        y=0.96,
    )

    x = np.arange(len(STREAMS))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    xlabels = [lbl for _, lbl in STREAMS]

    # Panel A: Updates
    ax = axes[0, 0]
    for (arm, label, color), off in zip(ARMS, offsets):
        vals = [data[s][arm]["updates"] for s, _ in STREAMS]
        ax.bar(x + off, vals, width=w, color=color, alpha=0.90, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.3)
    ax.set_ylabel("Total gradient updates")
    ax.set_title("A. Compute Budget: R5 Cuts Updates −46.5% vs. R4-A & −63.6% vs. Full Pass", fontweight="bold", loc="left", fontsize=9.8)
    ax.set_ylim(0, 365)
    # Annotate R5 totals cleanly
    for i, (s, _) in enumerate(STREAMS):
        v = data[s]["r5"]["updates"]
        ax.text(i + offsets[-1], v + 5, str(v), ha="center", va="bottom", fontsize=7.5, color="#00766C", fontweight="bold")

    # Panel B: Endpoint FT20 (%)
    ax = axes[0, 1]
    ax.axhline(frozen["ft20"], color="#1E293B", ls=":", lw=1.4, label=f"Frozen Step-0 ({frozen['ft20']:.2f}%)", zorder=2)
    for (arm, label, color), off in zip(ARMS, offsets):
        vals = [data[s][arm]["ft20"] for s, _ in STREAMS]
        ax.bar(x + off, vals, width=w, color=color, alpha=0.90, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.3)
    ax.set_ylabel("Endpoint FT20 (%)")
    ax.set_title("B. Downstream FT20: R5 (59.57%) Matches R3b (59.55%) at −29% Updates", fontweight="bold", loc="left", fontsize=9.6)
    ax.set_ylim(56.0, 61.55)
    # Highlight S4 peak and S6 full-pass drop
    ax.annotate("60.84%", xy=(3 + offsets[-1], data["S4"]["r5"]["ft20"]), xytext=(3 + offsets[-1], 61.12),
                ha="center", fontsize=7.6, color="#00766C", fontweight="bold")
    ax.annotate("56.77%", xy=(5 + offsets[0], data["S6"]["full_pass"]["ft20"]), xytext=(5 + offsets[0] - 0.05, 56.92),
                ha="center", fontsize=7.4, color="#475569", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.94)

    # Panel C: Endpoint CKA Drift
    ax = axes[1, 0]
    for (arm, label, color), off in zip(ARMS, offsets):
        vals = [data[s][arm]["cka"] for s, _ in STREAMS]
        ax.bar(x + off, vals, width=w, color=color, alpha=0.90)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.3)
    ax.set_ylabel("Endpoint CKA drift (↓ lower = safer)")
    ax.set_title("C. Representation Drift: R5 Halves Drift vs. R4-A (0.111 vs. 0.201)", fontweight="bold", loc="left", fontsize=9.6)
    ax.set_ylim(0, 0.68)
    ax.annotate("R4-A spike\n0.590", xy=(5 + offsets[2], data["S6"]["r4a"]["cka"]), xytext=(5 + offsets[2] + 0.12, 0.61),
                ha="center", fontsize=7.5, color="#A33E55", fontweight="bold")
    ax.annotate("R5:\n0.150", xy=(5 + offsets[3], data["S6"]["r5"]["cka"]), xytext=(5 + offsets[3] + 0.22, 0.28),
                arrowprops=dict(arrowstyle="->", color="#00766C", lw=1.0),
                ha="center", fontsize=7.5, color="#00766C", fontweight="bold")

    # Panel D: Endpoint cRank
    ax = axes[1, 1]
    ax.axhline(frozen["crank"], color="#1E293B", ls=":", lw=1.4, label=f"Frozen Step-0 ({frozen['crank']:.1f})", zorder=2)
    for (arm, label, color), off in zip(ARMS, offsets):
        vals = [data[s][arm]["crank"] for s, _ in STREAMS]
        ax.bar(x + off, vals, width=w, color=color, alpha=0.90, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.3)
    ax.set_ylabel("Endpoint Centered RankMe (↑ higher = healthier)")
    ax.set_title("D. Spectral Health: R5 Beats Full Pass & R4-A on 8/8 Streams (7/8 vs. R3b)", fontweight="bold", loc="left", fontsize=9.8)
    ax.set_ylim(70, 108.5)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.94)

    # Shared top legend
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.922), ncol=4, frameon=False, fontsize=9.2)

    out_fig = FIG_DIR / "fig53_cross_stream_robustness_seed1.png"
    fig.savefig(out_fig, dpi=220)
    plt.close(fig)
    print("\nSaved:", out_fig)


if __name__ == "__main__":
    main()
