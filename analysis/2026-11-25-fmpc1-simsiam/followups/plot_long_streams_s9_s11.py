"""Plot S9–S11 learning/control trajectories and the full 11-stream (S1–S11) comparison."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parent
TEST_DIR = ROOT / "results/cross_stream_robustness/results/test"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ARMS = [
    ("full_pass", "Full pass (0% rep)", "#64748B", ":"),
    ("r3b", "R3b fixed (16/blk)", "#D97706", "-."),
    ("r4a", "R4-A/B no-health (c=0.75)", "#A33E55", "--"),
    ("r5", "R5 health-guided (c=0.75)", "#00766C", "-"),
]

PHASE_COLORS = {
    "Day": "#F6CB6D",
    "Dusk": "#DE936B",
    "Night": "#7797BD",
    "Other": "#83AA93",
    "Dwell": "#8E839C",
}


def load_arm(stream_id: str, arm: str) -> dict:
    return json.loads((TEST_DIR / stream_id / "seed1" / f"{arm}.json").read_text(encoding="utf-8"))


def shade_phases(ax, rows: list[dict], alpha: float = 0.16) -> None:
    for r in rows[1:]:
        b = r["block"]
        ph = r["phase"]
        ax.axvspan(b - 0.5, b + 0.5, color=PHASE_COLORS.get(ph, "#E2E8F0"), alpha=alpha, lw=0)


def make_fig55() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    })

    streams = [
        ("S9", "S9 · Long heterogeneous (48 blks, T4)"),
        ("S10", "S10 · Recurring regimes (40 blks, RTX 2080)"),
        ("S11", "S11 · Abrupt late shift: Day×23 → Night×9 (32 blks, RTX 2080)"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(15.2, 11.0), dpi=220)
    fig.subplots_adjust(hspace=0.42, wspace=0.24, top=0.855, bottom=0.115, left=0.06, right=0.98)
    fig.suptitle(
        "Long-Horizon Cross-Stream Trajectories (S9–S11, Seed 1): Downstream kNN, Spectral Health (cRank / CKA), & Control Actions",
        fontsize=12.6,
        fontweight="bold",
        y=0.965,
    )

    for row_idx, (sid, stitle) in enumerate(streams):
        runs = {arm: load_arm(sid, arm) for arm, _, _, _ in ARMS}
        ref_rows = runs["r5"]["rows"]
        n_blks = len(ref_rows) - 1

        # Col 0: Cosine kNN (%) over blocks
        ax = axes[row_idx, 0]
        shade_phases(ax, ref_rows, alpha=0.17)
        for arm, label, color, ls in ARMS:
            pts = [(r["block"], 100.0 * r["probes"]["mean_knn"]) for r in runs[arm]["rows"] if r["probes_fresh"]]
            xs, ys = zip(*pts)
            lw = 2.2 if arm == "r5" else 1.55
            ax.plot(xs, ys, color=color, ls=ls, lw=lw, marker="o", ms=3.2, label=label if row_idx == 0 else None)
        if sid == "S11":
            ax.axvline(23.5, color="#1E293B", ls=":", lw=1.4)
            ax.text(23.9, ax.get_ylim()[0] + 0.5, "Night\nshift", fontsize=7.5, color="#1E293B", fontweight="bold")
        ax.set_xlim(0, n_blks + 0.5)
        ax.set_ylabel("Cosine kNN (%)")
        ax.set_title(f"{stitle}\nCosine kNN Trajectory", loc="left", fontweight="bold", fontsize=9.0)
        if row_idx == 2:
            ax.set_xlabel("Stream block")

        # Col 1: Centered RankMe (cRank) over blocks
        ax = axes[row_idx, 1]
        shade_phases(ax, ref_rows, alpha=0.17)
        for arm, label, color, ls in ARMS:
            # Plot at probe checkpoints where health is freshly measured for every arm
            pts = [(r["block"], r["health"]["centered_rank"]) for r in runs[arm]["rows"] if r["probes_fresh"]]
            xs, ys = zip(*pts)
            lw = 2.2 if arm == "r5" else 1.55
            ax.plot(xs, ys, color=color, ls=ls, lw=lw, marker="s", ms=3.0)
        if sid == "S11":
            ax.axvline(23.5, color="#1E293B", ls=":", lw=1.4)
        ax.set_xlim(0, n_blks + 0.5)
        ax.set_ylim(25, 110)
        ax.set_ylabel("Centered RankMe (cRank ↑)")
        ax.set_title(
            f"Endpoint FT20: R5 {100*runs['r5']['endpoint_finetune20']['mean_finetune20']:.2f}% vs "
            f"R4 {100*runs['r4a']['endpoint_finetune20']['mean_finetune20']:.2f}% / "
            f"FP {100*runs['full_pass']['endpoint_finetune20']['mean_finetune20']:.2f}%",
            loc="left", fontweight="bold", fontsize=8.8,
        )
        if row_idx == 2:
            ax.set_xlabel("Stream block")

        # Col 2: Block-wise updates a_k (R5 vs R4-A) + cumulative ratio annotation
        ax = axes[row_idx, 2]
        shade_phases(ax, ref_rows, alpha=0.18)
        blks = np.arange(1, n_blks + 1)
        a_r4 = [r["updates"] for r in runs["r4a"]["rows"][1:]]
        a_r5 = [r["updates"] for r in runs["r5"]["rows"][1:]]
        ax.step(blks, a_r4, where="mid", color="#A33E55", ls="--", lw=1.6, alpha=0.85, label="R4-A updates/blk" if row_idx == 0 else None)
        ax.bar(blks, a_r5, width=0.68, color="#00766C", alpha=0.72, label="R5 updates/blk" if row_idx == 0 else None)
        if sid == "S11":
            ax.axvline(23.5, color="#1E293B", ls=":", lw=1.4)
        ax.set_xlim(0.3, n_blks + 0.7)
        ax.set_ylim(0, 35)
        ax.set_ylabel("Updates $a_k$ / block")
        pct = 100.0 * (sum(a_r5) - sum(a_r4)) / sum(a_r4)
        ax.set_title(
            f"Control Actions: R5 {sum(a_r5)} vs R4-A {sum(a_r4)} ({pct:+.1f}%)",
            loc="left", fontweight="bold", fontsize=9.0,
        )
        if row_idx == 2:
            ax.set_xlabel("Stream block")

    # Shared top legend (methods) & bottom legend (phase shading)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.928), ncol=4, frameon=False, fontsize=9.2)
    phase_patches = [Patch(facecolor=PHASE_COLORS[p], alpha=0.45, label=p) for p in ("Day", "Other", "Dusk", "Night", "Dwell")]
    fig.legend(handles=phase_patches, loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=5, frameon=False, fontsize=9.0, title="Background Regime Shading", title_fontsize=8.5)

    out = FIG_DIR / "fig55_long_streams_s9_s11_trajectories.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved:", out)


def make_fig56() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    all_s = [f"S{i}" for i in range(1, 12)]
    short_s = [f"S{i}" for i in range(1, 9)]
    long_s = ["S9", "S10", "S11"]

    data = {}
    for sid in all_s:
        data[sid] = {}
        for arm, _, _, _ in ARMS:
            d = load_arm(sid, arm)
            last = d["rows"][-1]
            data[sid][arm] = {
                "updates": int(d["updates"]),
                "ft20": 100.0 * d["endpoint_finetune20"]["mean_finetune20"],
                "linear": 100.0 * last["probes"]["mean_linear"],
                "knn": 100.0 * last["probes"]["mean_knn"],
                "cka": float(last["health"]["cka_drift"]),
                "crank": float(last["health"]["centered_rank"]),
                "wall_s": float(d["timing"]["wall_s"]),
            }
    frozen_ft20 = 100.0 * load_arm("S1", "frozen")["endpoint_finetune20"]["mean_finetune20"]

    print("\n=== LONG HORIZON (S9–S11) AGGREGATE SUMMARY ===")
    for arm, lbl, _, _ in ARMS:
        u = [data[s][arm]["updates"] for s in long_s]
        ft = [data[s][arm]["ft20"] for s in long_s]
        ln = [data[s][arm]["linear"] for s in long_s]
        kn = [data[s][arm]["knn"] for s in long_s]
        ck = [data[s][arm]["cka"] for s in long_s]
        cr = [data[s][arm]["crank"] for s in long_s]
        wl = [data[s][arm]["wall_s"] for s in long_s]
        print(f"{lbl:<26} | sum_upd={sum(u):4d} | FT20={np.mean(ft):.2f}% | Lin={np.mean(ln):.2f}% | kNN={np.mean(kn):.2f}% | CKA={np.mean(ck):.3f} | cRank={np.mean(cr):.1f} | wall={sum(wl)/60:.1f}m")

    print("\n=== ALL 11 STREAMS (S1–S11) AGGREGATE SUMMARY ===")
    for arm, lbl, _, _ in ARMS:
        u = [data[s][arm]["updates"] for s in all_s]
        ft = [data[s][arm]["ft20"] for s in all_s]
        ln = [data[s][arm]["linear"] for s in all_s]
        kn = [data[s][arm]["knn"] for s in all_s]
        ck = [data[s][arm]["cka"] for s in all_s]
        cr = [data[s][arm]["crank"] for s in all_s]
        print(f"{lbl:<26} | sum_upd={sum(u):4d} | FT20={np.mean(ft):.2f}% (min {min(ft):.2f}%) | Lin={np.mean(ln):.2f}% | kNN={np.mean(kn):.2f}% | CKA={np.mean(ck):.3f} | cRank={np.mean(cr):.1f}")

    fig = plt.figure(figsize=(14.6, 8.6), dpi=220)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.24, top=0.87, bottom=0.09, left=0.06, right=0.98)
    fig.suptitle(
        "Full 11-Stream Robustness Suite (S1–S11, Seed 1): Health Feedback Prevents Long-Horizon Collapse",
        fontsize=13.0,
        fontweight="bold",
        y=0.96,
    )

    # Top spanning panel: FT20 across all 11 streams (S1-S8 | S9-S11)
    ax_top = fig.add_subplot(gs[0, :])
    x = np.arange(len(all_s))
    w = 0.19
    offs = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    ax_top.axvspan(7.5, 10.6, color="#00766C", alpha=0.06, zorder=0)
    ax_top.axvline(7.5, color="#334155", ls="--", lw=1.3, zorder=2)
    ax_top.axhline(frozen_ft20, color="#1E293B", ls=":", lw=1.4, label=f"Frozen Step-0 ({frozen_ft20:.2f}%)", zorder=2)
    for (arm, label, color, _), off in zip(ARMS, offs):
        vals = [data[s][arm]["ft20"] for s in all_s]
        ax_top.bar(x + off, vals, width=w, color=color, alpha=0.91, label=label, zorder=3)
    ax_top.text(3.5, 61.15, "Short & Medium Streams (S1–S8, 2–10 blocks)", ha="center", fontsize=9.2, fontweight="bold", color="#334155")
    ax_top.text(9.0, 61.15, "Long-Horizon Streams (S9–S11, 32–48 blocks)\nR5 beats ALL trained baselines 3 / 3!", ha="center", fontsize=9.0, fontweight="bold", color="#00766C")
    ax_top.set_xticks(x)
    ax_top.set_xticklabels([
        "S1\n(4b)", "S2\n(4b)", "S3\n(6b)", "S4\n(6b)", "S5\n(6b)", "S6\n(6b)", "S7\n(10b)", "S8\n(2b)",
        "S9\nHet. (48b)", "S10\nRec. (40b)", "S11\nShift (32b)"
    ], fontsize=8.4)
    ax_top.set_ylabel("Endpoint FT20 (%)")
    ax_top.set_ylim(53.0, 62.1)
    ax_top.set_title("A. Endpoint FT20 Across All 11 Streams: Long-Horizon Advantage Opens Up Sharply on S9–S11", loc="left", fontweight="bold", fontsize=10.0)
    ax_top.legend(loc="lower left", ncol=5, fontsize=8.3, frameon=True, framealpha=0.94)

    # Bottom-Left: Long-Horizon (S9–S11) Compute vs. FT20 Frontier
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_bl.axhline(frozen_ft20, color="#1E293B", ls=":", lw=1.2, alpha=0.7)
    ax_bl.text(1270, frozen_ft20 + 0.14, "Frozen Step-0 (59.39%)", ha="right", fontsize=8.0, color="#334155")
    for arm, label, color, _ in ARMS:
        mean_u = np.mean([data[s][arm]["updates"] for s in long_s])
        mean_ft = np.mean([data[s][arm]["ft20"] for s in long_s])
        mk = "*" if arm == "r5" else "o"
        sz = 210 if arm == "r5" else 105
        ax_bl.scatter(mean_u, mean_ft, color=color, marker=mk, s=sz, zorder=5, edgecolor="white", lw=0.9)
        dx, dy = (14, 8)
        if arm == "full_pass":
            dx, dy = (-85, 10)
        elif arm == "r4a":
            dx, dy = (-15, -24)
        elif arm == "r3b":
            dx, dy = (12, -14)
        elif arm == "r5":
            dx, dy = (12, 8)
        short_lbl = label.split(" (")[0]
        ax_bl.annotate(
            f"{short_lbl}\n({mean_u:.0f} upd, {mean_ft:.2f}%)",
            (mean_u, mean_ft), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.3, color=color, fontweight="bold",
        )
    ax_bl.set_xlabel("Mean gradient updates per long stream (S9–S11)")
    ax_bl.set_ylabel("Mean Endpoint FT20 (%)")
    ax_bl.set_xlim(420, 1380)
    ax_bl.set_ylim(54.8, 60.0)
    ax_bl.set_title("B. Long-Horizon Pareto Frontier (S9–S11 Mean)", loc="left", fontweight="bold", fontsize=10.0)

    # Bottom-Right: Long-Horizon (S9–S11) CKA Drift & cRank
    ax_br = fig.add_subplot(gs[1, 1])
    x3 = np.arange(len(long_s))
    for (arm, label, color, _), off in zip(ARMS, offs):
        vals = [data[s][arm]["cka"] for s in long_s]
        ax_br.bar(x3 + off, vals, width=w, color=color, alpha=0.90)
    ax_br.set_xticks(x3)
    ax_br.set_xticklabels(["S9 · Het. (48b)", "S10 · Rec. (40b)", "S11 · Shift (32b)"], fontsize=8.8)
    ax_br.set_ylabel("Endpoint CKA drift (↓ lower = safer)")
    ax_br.set_ylim(0, 0.98)
    ax_br.set_title("C. Long-Horizon Representation Drift (CKA Drift on S9–S11)", loc="left", fontweight="bold", fontsize=10.0)
    for i, s in enumerate(long_s):
        v_fp = data[s]["full_pass"]["cka"]
        v_r5 = data[s]["r5"]["cka"]
        ax_br.text(i + offs[0], v_fp + 0.02, f"{v_fp:.2f}", ha="center", fontsize=7.8, color="#475569", fontweight="bold")
        ax_br.text(i + offs[3], v_r5 + 0.02, f"{v_r5:.2f}", ha="center", fontsize=7.8, color="#00766C", fontweight="bold")

    out = FIG_DIR / "fig56_all_11_streams_summary.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    make_fig55()
    make_fig56()
