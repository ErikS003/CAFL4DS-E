"""Analyze and plot the overnight K, M, telemetry-fidelity, and health-probe efficiency sweeps."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
SWEEP_DIR = ROOT / "results/overnight_sweeps/results"
ARCHIVE_DIR = ROOT / "results/t4_final_5seed/ablations_abc"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TEAL = "#00766C"
CRIMSON = "#A33E55"
AMBER = "#D97706"
SLATE = "#334155"
BLUE = "#2563EB"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_archived_row(stream_key: str, arm: str) -> dict:
    """Extract standardized metrics from archived seed-1 c=0.75 R4/R5 JSON."""
    sub = "p121_s1" if stream_key == "p121" else "s16_s1"
    fname = "r5_nosat_c0p75.json" if arm == "R5" else "r4_nosat_c0p75.json"
    d = load_json(ARCHIVE_DIR / sub / fname)
    last = d["rows"][-1]
    active_blocks = sum(1 for r in d["rows"][1:] if r["updates"] > 0)
    return {
        "updates": int(last["cum_updates"]),
        "active_blocks": active_blocks,
        "policy_probes": active_blocks if arm == "R5" else 0,
        "ft20": 100.0 * d["endpoint_finetune20"]["mean_finetune20"],
        "knn": 100.0 * last["probes"]["mean_knn"],
        "linear": 100.0 * last["probes"]["mean_linear"],
        "cka": float(last["health"]["cka_drift"]),
        "crank": float(last["health"]["centered_rank"]),
        "train_s": float(d["summary"]["total_train_s"]),
    }


def load_sweep_row(stream_key: str, name: str) -> dict:
    d = load_json(SWEEP_DIR / stream_key / f"{name}.json")
    aud = d["audit"]
    t = d["timing"]
    return {
        "updates": int(d["update_count"]),
        "policy_probes": int(d["policy_probe_count"]),
        "ft20": 100.0 * d["endpoint_finetune20"]["mean_finetune20"],
        "knn": 100.0 * d["endpoint"]["mean_knn"],
        "linear": 100.0 * d["endpoint"]["mean_linear"],
        "cka": float(aud["cka_drift"]),
        "crank": float(aud["centered_rank"]),
        "train_s": float(t["train_s"]),
        "filter_s": float(t["filter_s"]),
        "controller_s": float(t["controller_s"]),
        "policy_probe_s": float(t["policy_probe_s"]),
        "wall_s": float(t["wall_s"]),
    }


def make_fig51() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=220)
    fig.subplots_adjust(hspace=0.34, wspace=0.25, top=0.90, bottom=0.08, left=0.07, right=0.96)
    fig.suptitle(
        "Overnight Sensitivity Sweeps (Seed 1, c = 0.75): Block Size K & Reference Subsample M",
        fontsize=13,
        fontweight="bold",
        y=0.96,
    )

    ks = [256, 512, 1024, 2048, 4096]
    ms = [16, 32, 64, 128, 256, 1024]

    # --- Panel A: Block Size K -> FT20 (P1.2.1 solid, s16 dashed) ---
    ax = axes[0, 0]
    for st, label_st, ls, mk_r5, mk_r4, alpha in [
        ("p121", "P1.2.1", "-", "o", "s", 1.0),
        ("s16", "s16", "--", "^", "v", 0.78),
    ]:
        y_r5, y_r4, u_r5 = [], [], []
        for k in ks:
            row5 = load_archived_row(st, "R5") if k == 1024 else load_sweep_row(st, f"block_{k}_R5")
            row4 = load_archived_row(st, "R4") if k == 1024 else load_sweep_row(st, f"block_{k}_R4")
            y_r5.append(row5["ft20"])
            y_r4.append(row4["ft20"])
            u_r5.append(row5["updates"])
        ax.plot(ks, y_r5, color=TEAL, ls=ls, marker=mk_r5, lw=2.0, ms=6.5, alpha=alpha, label=f"R5 Health ({label_st})")
        ax.plot(ks, y_r4, color=CRIMSON, ls=ls, marker=mk_r4, lw=1.7, ms=6.0, alpha=alpha, label=f"R4 No-Health ({label_st})")
        if st == "p121":
            for x, y, u in zip(ks, y_r5, u_r5):
                dy = 0.35 if x != 256 else -0.58
                ax.annotate(f"{u}u", (x, y), xytext=(0, 8 if dy > 0 else -13),
                            textcoords="offset points", ha="center", fontsize=7.8, color=TEAL, fontweight="bold")
    ax.axvspan(450, 1180, color=TEAL, alpha=0.07)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Block size K (arriving frames per control step)")
    ax.set_ylabel("Endpoint FT20 (%)")
    ax.set_title("A. Block-Size Sensitivity (R5 update counts on P1.2.1 annotated)", fontweight="bold", loc="left")
    ax.set_ylim(52.4, 60.4)
    ax.legend(fontsize=7.8, ncol=2, loc="lower right", frameon=True, framealpha=0.92)

    # --- Panel B: Reference Sample Size M -> FT20 ---
    ax = axes[0, 1]
    for st, label_st, ls, mk_r5, mk_r4, alpha in [
        ("p121", "P1.2.1", "-", "o", "s", 1.0),
        ("s16", "s16", "--", "^", "v", 0.78),
    ]:
        y_r5, y_r4 = [], []
        for m in ms:
            row5 = load_archived_row(st, "R5") if m == 128 else load_sweep_row(st, f"reference_{m}_R5")
            row4 = load_archived_row(st, "R4") if m == 128 else load_sweep_row(st, f"reference_{m}_R4")
            y_r5.append(row5["ft20"])
            y_r4.append(row4["ft20"])
        ax.plot(ms, y_r5, color=TEAL, ls=ls, marker=mk_r5, lw=2.0, ms=6.5, alpha=alpha, label=f"R5 Health ({label_st})")
        ax.plot(ms, y_r4, color=CRIMSON, ls=ls, marker=mk_r4, lw=1.7, ms=6.0, alpha=alpha, label=f"R4 No-Health ({label_st})")
    ax.axvline(128, color=SLATE, ls=":", lw=1.3, alpha=0.8)
    ax.text(136, 53.0, "Default\nM=128", fontsize=8, color=SLATE, fontweight="bold")
    ax.annotate("R4 collapses\n(53.56%)", xy=(1024, 53.56), xytext=(420, 54.1),
                arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.1),
                fontsize=7.8, color=CRIMSON, fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ms)
    ax.set_xticklabels([str(m) for m in ms])
    ax.set_xlabel("Frozen-reference sample size M (frames/block)")
    ax.set_ylabel("Endpoint FT20 (%)")
    ax.set_title("B. Reference Sample-Size Sensitivity (K = 1,024)", fontweight="bold", loc="left")
    ax.set_ylim(52.8, 62.6)
    ax.legend(fontsize=7.8, ncol=2, loc="upper right", frameon=True, framealpha=0.94)

    # --- Panel C: Fixed-Buffer Telemetry Fidelity vs. T4 Encoding Time ---
    ax = axes[1, 0]
    ta_s16 = load_json(SWEEP_DIR / "s16/telemetry_audit.json")
    ta_p121 = load_json(SWEEP_DIR / "p121/telemetry_audit.json")
    t_embed = [ta_s16["embedding_seconds"][str(m)] for m in ms]
    s16_id_r = [ta_s16["against_m1024"][str(m)]["info_density"]["pearson_r"] for m in ms]
    s16_wbr_r = [ta_s16["against_m1024"][str(m)]["within_block_redundancy"]["pearson_r"] for m in ms]
    p121_id_r = [ta_p121["against_m1024"][str(m)]["info_density"]["pearson_r"] for m in ms]
    p121_wbr_r = [ta_p121["against_m1024"][str(m)]["within_block_redundancy"]["pearson_r"] for m in ms]

    ax.plot(t_embed, s16_id_r, color=TEAL, marker="o", lw=2.1, ms=6.5, label="s16 info_density r")
    ax.plot(t_embed, s16_wbr_r, color=AMBER, marker="s", lw=2.0, ms=6.0, label="s16 redundancy r")
    ax.plot(t_embed, p121_id_r, color=TEAL, ls="--", marker="^", lw=1.6, ms=5.5, alpha=0.8, label="P1.2.1 info_density r")
    ax.plot(t_embed, p121_wbr_r, color=BLUE, ls="--", marker="D", lw=1.6, ms=5.0, alpha=0.8, label="P1.2.1 redundancy r")
    ax.axvline(ta_s16["embedding_seconds"]["128"], color=SLATE, ls=":", lw=1.3)
    ax.annotate(
        "M=128 knee:\n0.56 s/blk (8× faster)\nr ≥ 0.990 on both streams",
        xy=(ta_s16["embedding_seconds"]["128"], ta_s16["against_m1024"]["128"]["within_block_redundancy"]["pearson_r"]),
        xytext=(1.15, 0.62),
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.2),
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec=SLATE, alpha=0.95),
    )
    for m, x, y in zip(ms, t_embed, s16_id_r):
        if m in (16, 32, 64, 256, 1024):
            ax.annotate(f"M={m}", (x, y), xytext=(4, -12 if m != 1024 else -14),
                        textcoords="offset points", fontsize=7.5, color=SLATE)
    ax.set_xscale("log")
    ax.set_xlabel("Same-device T4 frozen-encoder latency per block (s, log scale)")
    ax.set_ylabel("Pearson r vs. full M = 1,024")
    ax.set_title("C. Telemetry Fidelity vs. Scoring Cost (Fixed-Buffer Audit)", fontweight="bold", loc="left")
    ax.set_ylim(0.15, 1.04)
    ax.legend(fontsize=7.8, loc="lower right", frameon=True, framealpha=0.92)

    # --- Panel D: Geometric Protection (cRank & CKA Drift on P1.2.1 across M) ---
    ax = axes[1, 1]
    cr_r5 = [load_archived_row("p121", "R5")["crank"] if m == 128 else load_sweep_row("p121", f"reference_{m}_R5")["crank"] for m in ms]
    cr_r4 = [load_archived_row("p121", "R4")["crank"] if m == 128 else load_sweep_row("p121", f"reference_{m}_R4")["crank"] for m in ms]
    cka_r5 = [load_archived_row("p121", "R5")["cka"] if m == 128 else load_sweep_row("p121", f"reference_{m}_R5")["cka"] for m in ms]
    cka_r4 = [load_archived_row("p121", "R4")["cka"] if m == 128 else load_sweep_row("p121", f"reference_{m}_R4")["cka"] for m in ms]

    x_idx = np.arange(len(ms))
    w = 0.34
    ax.bar(x_idx - w / 2, cr_r5, width=w, color=TEAL, alpha=0.88, label="R5 cRank (↑ better)")
    ax.bar(x_idx + w / 2, cr_r4, width=w, color=CRIMSON, alpha=0.72, label="R4 cRank (↑ better)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"M={m}" for m in ms])
    ax.set_ylabel("Endpoint Centered RankMe (cRank)", color=SLATE)
    ax.set_ylim(0, 82)
    ax.set_title("D. P1.2.1 Endpoint Geometry Across M (cRank bars, CKA lines)", fontweight="bold", loc="left")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x_idx, cka_r5, color="#0F4C45", marker="o", lw=2.0, ms=5.5, label="R5 CKA drift (↓ better)")
    ax2.plot(x_idx, cka_r4, color="#7F1D1D", ls="--", marker="s", lw=1.8, ms=5.0, label="R4 CKA drift (↓ better)")
    ax2.set_ylabel("Endpoint CKA Drift (↓ lower = less drift)", color="#7F1D1D")
    ax2.set_ylim(0.15, 0.85)
    ax2.grid(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, ncol=2, loc="upper right", frameon=True, framealpha=0.92)

    out = FIG_DIR / "fig51_overnight_sweeps_K_and_M.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved:", out)


def make_fig52() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=220)
    fig.subplots_adjust(wspace=0.30, top=0.82, bottom=0.14, left=0.07, right=0.97)
    fig.suptitle(
        "Health-Probe Efficiency Frontier on Tesla T4 (P1.2.1, Seed 1, c = 0.75)",
        fontsize=13,
        fontweight="bold",
        y=0.96,
    )

    pp_p121 = load_json(SWEEP_DIR / "p121/probe_profiles.json")["profiles"]
    ta_p121 = load_json(SWEEP_DIR / "p121/telemetry_audit.json")
    ref_p121_s = 55 * ta_p121["embedding_seconds"]["128"]  # ~30.7 s on T4

    # Same-device T4 per-update rate measured directly from health_B..E on P1.2.1
    b_row = load_sweep_row("p121", "health_B")
    t4_s_per_upd = b_row["train_s"] / b_row["updates"]  # ~1.008 s/upd on T4

    # Build comparable T4 deployment breakdown for P1.2.1
    arch_r4 = load_archived_row("p121", "R4")
    arch_r5 = load_archived_row("p121", "R5")
    arms_p121 = [
        ("R4 No-Health\n(0 probes)", arch_r4["updates"], 0, 0.0, arch_r4["ft20"], arch_r4["crank"], arch_r4["cka"], CRIMSON),
        ("R5 Full (A)\n(100% × every blk)", arch_r5["updates"], arch_r5["policy_probes"],
         arch_r5["policy_probes"] * pp_p121["1.0"]["median_seconds"], arch_r5["ft20"], arch_r5["crank"], arch_r5["cka"], SLATE),
    ]
    meta = [
        ("health_B", "R5 Half-Panel (B)\n(50% × every blk)", TEAL),
        ("health_C", "R5 Quarter-Panel (C)\n(25% × every blk)", "#0D9488"),
        ("health_D", "R5 Cadence-2 (D)\n(100% × every 2nd)", BLUE),
        ("health_E", "R5 Cadence-4 (E)\n(100% × every 4th)", AMBER),
    ]
    for key, lbl, col in meta:
        r = load_sweep_row("p121", key)
        arms_p121.append((lbl, r["updates"], r["policy_probes"], r["policy_probe_s"], r["ft20"], r["crank"], r["cka"], col))

    # --- Panel A: Total T4 Deployment Time (min) vs. Endpoint FT20 (%) on P1.2.1 ---
    ax = axes[0]
    for lbl, upd, npr, pr_s, ft20, cr, cka, col in arms_p121:
        # Use measured T4 train_s for B..E and T4-scaled train_s for archived A/R4
        train_s = upd * t4_s_per_upd
        total_min = (train_s + ref_p121_s + 2.1 + pr_s) / 60.0
        mk = "s" if "R4" in lbl else ("*" if "Full" in lbl else "o")
        ms = 11 if mk == "*" else 8.5
        ax.scatter(total_min, ft20, color=col, marker=mk, s=ms**2, zorder=5, edgecolor="white", linewidth=0.8)
        short = lbl.split("\n")[0]
        dx, dy = 0, 9
        if "Quarter" in short:
            dx, dy = -4, 10
        elif "Half" in short:
            dx, dy = -12, -26
        elif "Cadence-4" in short:
            dx, dy = 10, -4
        elif "Cadence-2" in short:
            dx, dy = 8, 6
        elif "R4" in short:
            dx, dy = -34, 10
        elif "Full" in short:
            dx, dy = -22, 10
        ax.annotate(
            f"{short}\n({ft20:.2f}%, {total_min:.1f}m)",
            (total_min, ft20),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.8,
            color=col,
            fontweight="bold",
        )
    ax.axvline((arch_r4["updates"] * t4_s_per_upd + ref_p121_s + 2.1) / 60.0, color=CRIMSON, ls=":", lw=1.2, alpha=0.6)
    ax.axhline(arch_r4["ft20"], color=CRIMSON, ls=":", lw=1.2, alpha=0.6)
    ax.set_xlabel("Same-device T4 deployment time: train + scoring + online probes (min)")
    ax.set_ylabel("P1.2.1 Endpoint FT20 (%)")
    ax.set_title("A. Deployment Pareto: Cheaper Probes Beat R4 on Speed & FT20", fontweight="bold", loc="left", fontsize=9.8)
    ax.set_xlim(14.2, 22.3)
    ax.set_ylim(57.2, 59.35)

    # --- Panel B: Stacked T4 Deployment Time Breakdown (P1.2.1) ---
    ax = axes[1]
    y_pos = np.arange(len(arms_p121))[::-1]
    train_mins = [a[1] * t4_s_per_upd / 60.0 for a in arms_p121]
    ref_mins = [(ref_p121_s + 2.1) / 60.0 for _ in arms_p121]
    probe_mins = [a[3] / 60.0 for a in arms_p121]
    labels = [a[0] for a in arms_p121]

    ax.barh(y_pos, train_mins, color="#64748B", alpha=0.88, height=0.58, label="SSL Training")
    ax.barh(y_pos, ref_mins, left=train_mins, color="#94A3B8", alpha=0.85, height=0.58, label="M=128 Ref + Filter")
    left2 = [a + b for a, b in zip(train_mins, ref_mins)]
    ax.barh(y_pos, probe_mins, left=left2, color=TEAL, alpha=0.92, height=0.58, label="Online Health Probes")

    for yp, l2, pm, a in zip(y_pos, left2, probe_mins, arms_p121):
        tot = l2 + pm
        ax.text(tot + 0.28, yp, f"{tot:.1f}m | probe {a[3]:.0f}s | cRank {a[5]:.1f}",
                va="center", fontsize=7.8, color=SLATE, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlabel("Same-device Tesla T4 Deployment Time (minutes)")
    ax.set_title("B. P1.2.1 T4 Deployment Wall-Time Breakdown (2×–4× Probe Reduction)", fontweight="bold", loc="left", fontsize=9.8, pad=22)
    ax.set_xlim(0, 31.5)
    ax.legend(fontsize=8.0, ncol=3, loc="upper left", bbox_to_anchor=(0.0, 1.09), frameon=False)

    out = FIG_DIR / "fig52_health_probe_efficiency.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved:", out)

    # Print clean summary table for stdout verification
    print("\n=== P1.2.1 T4 Deployment Breakdown ===")
    for lbl, upd, npr, pr_s, ft20, cr, cka, _ in arms_p121:
        tot_min = (upd * t4_s_per_upd + ref_p121_s + 2.1 + pr_s) / 60.0
        print(f"{lbl.splitlines()[0]:<22} upd={upd:4d} probes={npr:2d} probe_s={pr_s:5.1f}s total={tot_min:5.2f}m FT20={ft20:.2f}% cRank={cr:.1f} CKA={cka:.3f}")


if __name__ == "__main__":
    make_fig51()
    make_fig52()
