"""Complete 5-Seed Statistical Consolidation & Publication Figures for `sat = 1, c = 0.75, M = 128`:
Covers ALL 10 arms across Seeds 1-5 on BOTH P1.2.1 and s16:
  Causal Streaming:
    1. Full Pass (0% Replay)
    2. Full Pass + 50% Replay
    3. Rand-Spread (Upd-Matched, 0% Replay)
    4. Rand-Spread (Comp-Matched, 0% Replay)
    5. Rand-Spread (Upd-Matched, +50% Replay)
    6. Rand-Spread (Comp-Matched, +50% Replay)
    7. Ours w/o Health (Feedforward, c=0.75)
    8. Ours: Health-Guided (c=0.75, sat=1, M=128)
  Offline IID Reference (Appendix B):
    9. IID Shuffled (Upd-Matched)
   10. IID Shuffled (Comp-Matched)

Generates:
  - fig47_main_5seed_c0p75_comparison.png
  - fig48_c0p75_5seed_p121_trajectories.png
  - fig49_c0p75_5seed_controller_internals.png
  - fig50_c0p75_5seed_s16_trajectories.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import analyze_main_3seed_c0p75 as m3

REFERENCE_RUNS = Path(__file__).resolve().parent / "reference_runs"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "five-seed-streaming"
SEEDS = (1, 2, 3, 4, 5)


def collect_5seed(stream_tag: str, results_dir: Path = REFERENCE_RUNS) -> dict[str, list[dict]]:
    is_s16 = (stream_tag == "s16")
    fold = "s16" if is_s16 else "p121"
    ablations = results_dir / "t4_final_5seed" / "ablations_abc"
    baselines = results_dir / "t4_final_5seed" / "main_3seed_c0p75"
    specs = [
        ("Full Pass (0% Replay)", "none", False,
         lambda s: (
             (results_dir / "seed1/phase1/accept_all.json" if s == 1 else results_dir / f"seed{s}/ablation/accept_all.json",
              results_dir / f"seed{s}/ft20/accept_all.json")
             if is_s16 else
             (results_dir / f"p121-seed{s}/fmpc3/accept_all_1747.json",
              results_dir / f"p121-seed{s}/ft20/accept_all_1747.json")
         )),
        ("Full Pass + 50% Replay", "none", False,
         lambda s: (baselines / f"{fold}_s{s}/full_replay50.json", None)),
        ("Rand-Spread (Upd, 0% Rep)", "none", False,
         lambda s: (baselines / f"{fold}_s{s}/rand_upd_rep0.json", None)),
        ("Rand-Spread (Comp, 0% Rep)", "none", False,
         lambda s: (baselines / f"{fold}_s{s}/rand_comp_rep0.json", None)),
        ("Rand-Spread (Upd, +50% Rep)", "none", False,
         lambda s: (baselines / f"{fold}_s{s}/rand_upd_rep50.json", None)),
        ("Rand-Spread (Comp, +50% Rep)", "none", False,
         lambda s: (baselines / f"{fold}_s{s}/rand_comp_rep50.json", None)),
        ("Ours w/o Health (c=0.75)", "m128", False,
         lambda s: (ablations / f"{fold}_s{s}/r4_nosat_c0p75.json", None)),
        ("Ours: Health-Guided (c=0.75)", "m128", True,
         lambda s: (ablations / f"{fold}_s{s}/r5_nosat_c0p75.json", None)),
        ("IID Shuffled (Upd-Matched)", "none", False,
         lambda s: (baselines / f"{fold}_s{s}/iid_upd_match.json", None)),
        ("IID Shuffled (Comp-Matched)", "none", False,
         lambda s: (baselines / f"{fold}_s{s}/iid_comp_match.json", None)),
    ]
    return {name: [m3.load_run(*fn(s), zref_mode=zm, is_r5=is5, is_s16=is_s16) for s in SEEDS] for name, zm, is5, fn in specs}


def print_5seed_table(title: str, data: dict[str, list[dict]]) -> None:
    print(f"\n{'='*134}")
    print(f"  {title}")
    print(f"{'='*134}")
    hdr = f"  {'Arm':30s} | {'Upd':>9s} | {'E2E(m)':>9s} | {'cRank ↑':>10s} | {'CKA ↓':>10s} | {'Lin (%)':>11s} | {'kNN (%)':>11s} | {'FT20 (%)':>11s} | {'ΔFT20':>10s}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for name, runs in data.items():
        m = lambda k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs], ddof=1)))
        u, e2, cr, ck, ln, kn, ft, fd = m("upd"), m("e2e_min"), m("cRank"), m("cka"), m("lin"), m("knn"), m("ft20"), m("ftd")
        print(
            f"  {name:30s} | {u[0]:5.0f}±{u[1]:3.0f} | {e2[0]:4.2f}±{e2[1]:4.2f} | "
            f"{cr[0]:5.1f}±{cr[1]:4.1f} | {ck[0]:5.3f}±{ck[1]:5.3f} | "
            f"{ln[0]:5.2f}±{ln[1]:4.2f} | {kn[0]:5.2f}±{kn[1]:4.2f} | "
            f"{ft[0]:5.2f}±{ft[1]:4.2f} | {fd[0]:+5.2f}±{fd[1]:4.2f}"
        )

    ours = data["Ours: Health-Guided (c=0.75)"]
    print("\n  Paired Deltas & Paired t-test p-values: Ours vs. Baselines (5 Seeds):")
    for bname, base in data.items():
        if bname == "Ours: Health-Guided (c=0.75)":
            continue
        parts = []
        for k, lbl, higher in [("upd","Upd",False), ("cRank","cR",True), ("cka","CKA",False), ("lin","Lin",True), ("knn","kNN",True), ("ft20","FT20",True)]:
            o_v = np.array([o[k] for o in ours])
            b_v = np.array([b[k] for b in base])
            diff = o_v - b_v
            wins = int(np.sum(diff > 0) if higher else np.sum(diff < 0))
            if np.allclose(diff, 0.0):
                pstr = ""
            elif np.ptp(diff) == 0:
                pstr = " p<.001"
            else:
                _, pv = stats.ttest_rel(o_v, b_v)
                pstr = f" p={pv:.3f}" if pv >= 0.001 else " p<.001"
            parts.append(f"{lbl}={np.mean(diff):+.2f}({wins}/5{pstr})")
        print(f"    vs {bname:28s}: " + " | ".join(parts))

    print("\n  Strictly Online Live Ridge Forecast Skill Over Persistence (5 Seeds):")
    for mk, mlbl in [("cka_drift", "CKA Drift"), ("centered_rank", "Centered RankMe")]:
        rms = [r["ridge_skill"][mk]["rmse_skill_pct"] for r in ours]
        mas = [r["ridge_skill"][mk]["mae_skill_pct"] for r in ours]
        rm_m = [r["ridge_skill"][mk]["rmse_model"] for r in ours]
        rm_p = [r["ridge_skill"][mk]["rmse_persistence"] for r in ours]
        wins = sum(1 for x in rms if x > 0)
        _, pval = stats.ttest_rel(rm_m, rm_p)
        print(
            f"    {mlbl:16s}: RMSE_m={np.mean(rm_m):.4f}±{np.std(rm_m,ddof=1):.4f} vs Pers={np.mean(rm_p):.4f}±{np.std(rm_p,ddof=1):.4f} | "
            f"RMSE Skill={np.mean(rms):+.1f}±{np.std(rms, ddof=1):.1f}% ({wins}/5, {[round(x,1) for x in rms]}) | "
            f"MAE Skill={np.mean(mas):+.1f}±{np.std(mas, ddof=1):.1f}% | p={pval:.4f}"
        )


def plot_fig47_comparison(p121: dict[str, list[dict]], s16: dict[str, list[dict]], out: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.2,
        "axes.titlesize": 9.4, "axes.titleweight": "bold",
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
        "axes.spines.top": False, "axes.spines.right": False,
    })
    arms = [
        ("Full Pass (0% Replay)",        "Full\n(0%)",     "#475569"),
        ("Full Pass + 50% Replay",       "Full\n(+50%)",   "#94a3b8"),
        ("Rand-Spread (Upd, 0% Rep)",    "Rand U\n(0%)",   "#0284c7"),
        ("Rand-Spread (Comp, 0% Rep)",   "Rand C\n(0%)",   "#38bdf8"),
        ("Rand-Spread (Upd, +50% Rep)",  "Rand U\n(+50%)", "#0f766e"),
        ("Rand-Spread (Comp, +50% Rep)", "Rand C\n(+50%)", "#14b8a6"),
        ("Ours w/o Health (c=0.75)",     "No\nHealth",     "#e67e22"),
        ("Ours: Health-Guided (c=0.75)", "Ours",           "#c62828"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 7.5), dpi=220)
    metrics = [
        ("ft20", "20-Step Fine-Tune FT20 (%) ↑", True),
        ("lin",  "Non-Frozen Linear Probe (%) ↑", True),
        ("knn",  "Cosine kNN (%) ↑", True),
        ("cRank","Centered RankMe (cRank) ↑", False),
    ]
    for row_i, (st_lbl, data) in enumerate([("P1.2.1 (55-Block Real-Drive)", p121), ("s16 (16-Block Dwell-Skewed)", s16)]):
        s0_map = {
            "ft20": float(np.mean([r["ft0"] for r in data["Ours: Health-Guided (c=0.75)"]])),
            "lin":  float(np.mean([r["lin_t"][0] for r in data["Ours: Health-Guided (c=0.75)"]])),
            "knn":  float(np.mean([r["knn_t"][0] for r in data["Ours: Health-Guided (c=0.75)"]])),
        }
        x = np.arange(len(arms))
        for col_i, (mk, mtitle, show_s0) in enumerate(metrics):
            ax = axes[row_i, col_i]
            means = [float(np.mean([r[mk] for r in data[a[0]]])) for a in arms]
            ses = [float(np.std([r[mk] for r in data[a[0]]], ddof=1) / np.sqrt(len(SEEDS))) for a in arms]
            cols = [a[2] for a in arms]
            bars = ax.bar(x, means, yerr=ses, capsize=2.8, width=0.68, color=cols, edgecolor="#1e293b", linewidth=0.65, zorder=3)
            bars[7].set_linewidth(1.8)
            ax.axvline(1.5, color="#cbd5e1", ls="--", lw=0.9, zorder=2)
            ax.axvline(5.5, color="#cbd5e1", ls="--", lw=0.9, zorder=2)
            if show_s0:
                ax.axhline(s0_map[mk], color="#334155", ls=":", lw=1.1, zorder=2)

            lo = min(m - s for m, s in zip(means, ses))
            hi = max(m + s for m, s in zip(means, ses))
            pad = max(1.1, (hi - lo) * 0.26) if mk != "cRank" else (hi - lo) * 0.24
            ax.set_ylim(max(0, lo - pad * 0.75), hi + pad * 1.15)
            for xi, (m, s) in enumerate(zip(means, ses)):
                fmt = f"{m:.1f}" if mk == "cRank" else f"{m:.2f}"
                ax.text(xi, m + s + pad * 0.10, fmt, ha="center", va="bottom",
                        fontsize=6.5, fontweight="bold" if xi == 7 else "normal", color="#0f172a")
            ax.set_xticks(x)
            ax.set_xticklabels([a[1] for a in arms], fontsize=6.5)
            if row_i == 0:
                ax.set_title(mtitle)
            if col_i == 0:
                ax.set_ylabel(f"{st_lbl}\nScore")

    fig.suptitle("Distilled Five-Seed Causal Streaming Comparison (sat = 1, c = 0.75, M = 128; Seeds 1–5 Mean ± SE)",
                 fontsize=11.6, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


def plot_trajectories(data: dict[str, list[dict]], stream_tag: str, out_path: Path) -> None:
    is_s16 = (stream_tag == "s16")
    max_blk = 16 if is_s16 else 55
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.4,
        "axes.titlesize": 9.6, "axes.titleweight": "bold",
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
        "axes.spines.top": False, "axes.spines.right": False,
    })
    arm_styles = [
        ("Ours: Health-Guided (c=0.75)", "#c62828", "-",  "o"),
        ("Ours w/o Health (c=0.75)",     "#e67e22", "--", "s"),
        ("Rand-Spread (Upd, +50% Rep)",  "#0f766e", "-.", "v"),
        ("Rand-Spread (Upd, 0% Rep)",    "#0284c7", "--", "^"),
        ("Full Pass + 50% Replay",       "#64748b", "-.", "P"),
        ("Full Pass (0% Replay)",        "#334155", ":",  "D"),
    ]
    shades = (
        [(1.5, 4.5, "#94a3b8", "Dwell"), (7.5, 9.5, "#94a3b8", "Dwell"), (10.5, 12.5, "#94a3b8", "Dwell")]
        if is_s16 else
        [(0.5, 11.5, "#fef9c3", "Day · Clear"), (11.5, 26.5, "#dbeafe", "Day · Overcast / Rain / Snow"),
         (26.5, 30.5, "#fed7aa", "Dusk"), (30.5, 55.5, "#cbd5e1", "Extended Night Eras (Clear / Rain / Snow)")]
    )

    fig = plt.figure(figsize=(13.8, 8.6), dpi=220)
    gs = gridspec.GridSpec(3, 3, height_ratios=[1.0, 1.0, 0.58], hspace=0.38, wspace=0.25)
    ax_knn = fig.add_subplot(gs[0, 0])
    ax_lin = fig.add_subplot(gs[0, 1])
    ax_ft  = fig.add_subplot(gs[0, 2])
    ax_cka = fig.add_subplot(gs[1, 0])
    ax_cr  = fig.add_subplot(gs[1, 1])
    ax_ssl = fig.add_subplot(gs[1, 2])
    ax_upd = fig.add_subplot(gs[2, :])

    for ax in [ax_knn, ax_lin, ax_ft, ax_cka, ax_cr, ax_ssl, ax_upd]:
        for x0, x1, col, _ in shades:
            ax.axvspan(x0, x1, color=col, alpha=0.14, lw=0, zorder=0)

    s0_knn = float(np.mean([r["knn_t"][0] for r in data["Ours: Health-Guided (c=0.75)"]]))
    s0_lin = float(np.mean([r["lin_t"][0] for r in data["Ours: Health-Guided (c=0.75)"]]))
    s0_ft  = float(np.mean([r["ft0"] for r in data["Ours: Health-Guided (c=0.75)"]]))
    ax_knn.axhline(s0_knn, color="#64748b", ls=":", lw=1.1)
    ax_lin.axhline(s0_lin, color="#64748b", ls=":", lw=1.1)
    ax_ft.axhline(s0_ft, color="#64748b", ls=":", lw=1.1)

    jits = np.linspace(-2.0, 2.0, len(arm_styles)) * (max_blk / 55.0)
    for idx_a, (name, col, ls, mk) in enumerate(arm_styles):
        runs = data[name]
        blks = runs[0]["blocks"]
        pblks = runs[0]["probe_blks"]
        lw = 2.3 if "Health-Guided" in name else 1.45
        zo = 6 if "Health-Guided" in name else 3
        ms = 4.4 if "Health-Guided" in name else 3.3

        m, se = m3.agg_arr(runs, "knn_t")
        ax_knn.plot(pblks, m, color=col, ls=ls, lw=lw, marker=mk, ms=ms, label=name, zorder=zo)
        ax_knn.fill_between(pblks, m - se, m + se, color=col, alpha=0.10, lw=0, zorder=zo - 1)

        m, se = m3.agg_arr(runs, "lin_t")
        ax_lin.plot(pblks, m, color=col, ls=ls, lw=lw, marker=mk, ms=ms, zorder=zo)
        ax_lin.fill_between(pblks, m - se, m + se, color=col, alpha=0.10, lw=0, zorder=zo - 1)

        ft0_m = float(np.mean([r["ft0"] for r in runs]))
        ft1_v = [r["ft20"] for r in runs]
        ft1_m, ft1_se = float(np.mean(ft1_v)), float(np.std(ft1_v, ddof=1) / np.sqrt(len(ft1_v)))
        ax_ft.plot([0, max_blk + jits[idx_a]], [ft0_m, ft1_m], color=col, ls="--", lw=1.15, alpha=0.75, zorder=zo)
        ax_ft.errorbar([max_blk + jits[idx_a]], [ft1_m], yerr=[ft1_se], fmt=mk, color=col, ms=ms + 1.6, capsize=2.8, elinewidth=1.2, zorder=zo + 1)

        if runs[0]["health_dense"]:
            m, se = m3.agg_arr(runs, "cka_all")
            ax_cka.plot(blks, m, color=col, ls=ls, lw=lw, zorder=zo)
            ax_cka.fill_between(blks, m - se, m + se, color=col, alpha=0.10, lw=0, zorder=zo - 1)
            m, se = m3.agg_arr(runs, "cr_all")
            ax_cr.plot(blks, m, color=col, ls=ls, lw=lw, zorder=zo)
            ax_cr.fill_between(blks, m - se, m + se, color=col, alpha=0.10, lw=0, zorder=zo - 1)
        else:
            m, se = m3.agg_arr(runs, "cka_p")
            ax_cka.plot(pblks, m, color=col, ls=ls, lw=lw, marker=mk, ms=3.0, zorder=zo)
            ax_cka.fill_between(pblks, m - se, m + se, color=col, alpha=0.10, lw=0, zorder=zo - 1)
            m, se = m3.agg_arr(runs, "cr_p")
            ax_cr.plot(pblks, m, color=col, ls=ls, lw=lw, marker=mk, ms=3.0, zorder=zo)
            ax_cr.fill_between(pblks, m - se, m + se, color=col, alpha=0.10, lw=0, zorder=zo - 1)

        m, se = m3.agg_arr(runs, "loss_t")
        v = ~np.isnan(m)
        ax_ssl.plot(blks[v], m[v], color=col, ls=ls, lw=lw, marker=mk if is_s16 else None, ms=3.1, zorder=zo)

        if name in ("Ours: Health-Guided (c=0.75)", "Ours w/o Health (c=0.75)", "Rand-Spread (Upd, +50% Rep)", "Full Pass (0% Replay)"):
            m, se = m3.agg_arr(runs, "upd_t")
            ax_upd.step(blks[1:], m[1:], where="mid", color=col, ls=ls, lw=lw, zorder=zo)
            if "Health-Guided" in name:
                ax_upd.fill_between(blks[1:], (m - se)[1:], (m + se)[1:], step="mid", color=col, alpha=0.12, lw=0, zorder=zo - 1)

    ax_knn.set_title("Cosine kNN (%) ↑"); ax_knn.set_ylabel("5-Task Mean (%)")
    ax_lin.set_title("Non-Frozen Linear Probe (%) ↑"); ax_lin.set_ylabel("5-Task Mean (%)")
    ax_ft.set_title("20-Step Fine-Tuning FT20 (%) ↑"); ax_ft.set_ylabel("5-Task Mean (%)")
    ax_ft.text(0.03, 0.04, "FT20 evaluated at Block 0 & endpoint\n(5-seed Mean ± SE)",
               transform=ax_ft.transAxes, ha="left", va="bottom", fontsize=7.0, style="italic", color="#475569",
               bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#cbd5e1", lw=0.6))
    ax_cka.set_title("CKA Drift from Step-0 ↓"); ax_cka.set_ylabel("1 − LinearCKA")
    ax_cr.set_title("Centered RankMe (cRank) ↑"); ax_cr.set_ylabel("Effective Spectral Rank")
    ax_ssl.set_title("SimSiam SSL Loss (Active Blocks)"); ax_ssl.set_ylabel("Negative Cosine Sim.")
    ax_upd.set_title("Per-Block Gradient Updates Selected (a_k) — Ours vs. Feedforward, Random-Spread & Full Pass")
    ax_upd.set_ylabel("Updates / Block")
    ax_upd.set_xlabel(f"Macro-Block k ({'s16 — 16 Blocks, Shaded = Dwell' if is_s16 else 'P1.2.1 — 55 Blocks'})")
    ax_upd.set_ylim(-1.8, 39.5); ax_upd.set_yticks([0, 4, 8, 12, 16, 24, 32])

    for ax in [ax_knn, ax_lin, ax_cka, ax_cr, ax_ssl]:
        ax.set_xlabel("Macro-Block k"); ax.set_xlim(-0.5, max_blk + 0.8)
    ax_ft.set_xlabel("Macro-Block k"); ax_ft.set_xlim(-1.2 if not is_s16 else -0.6, max_blk + (4.2 if not is_s16 else 1.6))
    ax_upd.set_xlim(0.4, max_blk + 0.6)
    for x0, x1, _, lbl in shades:
        ax_upd.text(0.5 * (x0 + x1), 37.8, lbl, ha="center", va="top", fontsize=7.5, fontweight="bold", color="#334155")

    handles, labels = ax_knn.get_legend_handles_labels()
    handles.append(plt.Line2D([0], [0], color="#64748b", ls=":", lw=1.2))
    labels.append("Step-0 Frozen DINO")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.962), ncol=4, frameon=True, edgecolor="#cbd5e1", fontsize=8.0)
    st_title = "s16" if is_s16 else "P1.2.1"
    fig.suptitle(f"{st_title} Five-Seed Learning Trajectories (sat = 1, c = 0.75, M = 128; Seeds 1–5 Mean ± SE)",
                 fontsize=12.0, fontweight="bold", y=0.992)
    plt.subplots_adjust(top=0.872, bottom=0.068, left=0.062, right=0.985)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def plot_fig49_internals_5seed(p121: dict[str, list[dict]], s16: dict[str, list[dict]], out: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.4,
        "axes.titlesize": 9.6, "axes.titleweight": "bold",
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(3, 2, figsize=(13.8, 9.6), dpi=220, gridspec_kw={"hspace": 0.36, "wspace": 0.18})
    configs = [
        (0, "P1.2.1 (55 Blocks)", p121["Ours: Health-Guided (c=0.75)"], 55,
         [(0.5, 11.5, "#fef9c3", "Day·Clear"), (11.5, 26.5, "#dbeafe", "Day·Weather"),
          (26.5, 30.5, "#fed7aa", "Dusk"), (30.5, 55.5, "#cbd5e1", "Extended Night")]),
        (1, "s16 (16 Blocks, Shaded = Dwell)", s16["Ours: Health-Guided (c=0.75)"], 16,
         [(1.5, 4.5, "#94a3b8", "Dwell"), (7.5, 9.5, "#94a3b8", "Dwell"), (10.5, 12.5, "#94a3b8", "Dwell")]),
    ]
    for col_i, st_lbl, runs, T, shades in configs:
        decs = [m3.decompose_r5_run(r) for r in runs]
        ks = np.arange(1, T + 1)

        def m_se(k: str) -> tuple[np.ndarray, np.ndarray]:
            return m3.mean_and_se(np.vstack([d[k] for d in decs]))

        ax_a, ax_r, ax_p = axes[0, col_i], axes[1, col_i], axes[2, col_i]
        for ax in (ax_a, ax_r, ax_p):
            for x0, x1, c_sh, _ in shades:
                ax.axvspan(x0, x1, color=c_sh, alpha=0.15, lw=0, zorder=0)
            ax.set_xlim(0.4, T + 0.6)

        m5, se5 = m_se("a_r5")
        m4, _ = m_se("a_r4_cf")
        ax_a.step(ks, m4, where="mid", color="#e67e22", ls="--", lw=1.6, label="Counterfactual Feedforward a* (R_rate = 0)")
        ax_a.step(ks, m5, where="mid", color="#c62828", ls="-",  lw=2.2, label="Chosen Action a_k (Ours, Health-Guided)")
        ax_a.fill_between(ks, m5 - se5, m5 + se5, step="mid", color="#c62828", alpha=0.14, lw=0)
        ax_a.set_ylim(-1.8, 39.5); ax_a.set_yticks([0, 4, 8, 12, 16, 24, 32])
        ax_a.set_title(f"{st_lbl} — Actions Selected Over Time")
        if col_i == 0:
            ax_a.set_ylabel("Updates / Block (a_k)")
            ax_a.legend(loc="lower left", fontsize=7.6, framealpha=0.92)
        for x0, x1, _, lbl in shades:
            ax_a.text(0.5 * (x0 + x1), 37.8, lbl, ha="center", va="top", fontsize=7.4, fontweight="bold", color="#334155")

        rl_m, _ = m_se("rl"); cu_m, _ = m_se("neg_cu")
        rc_m, _ = m_se("rr_cka"); rk_m, _ = m_se("rr_cr")
        rf_m, _ = m_se("rr_cf"); jt_m, _ = m_se("j_tot")
        ax_r.axhline(0.0, color="#334155", lw=0.8)
        ax_r.bar(ks, rl_m, width=0.72, color="#16a34a", alpha=0.78, label="R_learn (+)", zorder=2)
        ax_r.bar(ks, cu_m, width=0.72, color="#64748b", alpha=0.75, label="−C_upd (−)", zorder=2)
        ax_r.bar(ks, rc_m, bottom=cu_m, width=0.72, color="#dc2626", alpha=0.85, label="R_rate: CKA (−)", zorder=2)
        ax_r.bar(ks, rk_m, bottom=cu_m + rc_m, width=0.72, color="#7c3aed", alpha=0.82, label="R_rate: cRank (−/+)", zorder=2)
        ax_r.plot(ks, jt_m, color="#0f172a", lw=1.6, marker="o", ms=2.6, label="Net Objective J_k(a_k)", zorder=4)
        ax_r.plot(ks, rf_m, color="#b91c1c", ls=":", lw=1.6, label="Counterfactual R_rate(a_R4*) [Deterrence]", zorder=4)
        ax_r.set_title(f"{st_lbl} — Exact 3-Piece Objective Decomposition")
        if col_i == 0:
            ax_r.set_ylabel("Objective Terms")
            ax_r.legend(loc="upper right", ncol=2, fontsize=6.9, framealpha=0.92)

        sk_c_m, sk_c_se = m_se("cum_skill_cka")
        sk_r_m, sk_r_se = m_se("cum_skill_cr")
        ax_p.axhline(0.0, color="#334155", ls="--", lw=1.1, label="Persistence Baseline (0% Skill)")
        vc = ~np.isnan(sk_c_m); vr = ~np.isnan(sk_r_m)
        ax_p.plot(ks[vc], sk_c_m[vc], color="#dc2626", lw=2.0, marker="o", ms=2.8, label="Live Ridge CKA Drift RMSE Skill (%)")
        ax_p.fill_between(ks[vc], (sk_c_m - sk_c_se)[vc], (sk_c_m + sk_c_se)[vc], color="#dc2626", alpha=0.14, lw=0)
        ax_p.plot(ks[vr], sk_r_m[vr], color="#2563eb", lw=2.0, marker="s", ms=2.8, label="Live Ridge Centered RankMe RMSE Skill (%)")
        ax_p.fill_between(ks[vr], (sk_r_m - sk_r_se)[vr], (sk_r_m + sk_r_se)[vr], color="#2563eb", alpha=0.14, lw=0)
        ax_p.set_title(f"{st_lbl.split(' (')[0]} — Online Predictor vs. Persistence (Cumul. RMSE Skill %)")
        ax_p.set_xlabel("Macro-Block k")
        if col_i == 0:
            ax_p.set_ylabel("Cumulative RMSE Skill (%) ↑")
            ax_p.legend(loc="upper right", fontsize=7.4, framealpha=0.92)
        dy_c = -6.0 if T == 55 else 5.5
        dy_r = 5.5 if T == 55 else 6.0
        ax_p.annotate(f"End: {sk_c_m[vc][-1]:+.1f}%", xy=(ks[vc][-1], sk_c_m[vc][-1]),
                      xytext=(ks[vc][-1] - (8.0 if T == 55 else 2.8), sk_c_m[vc][-1] + dy_c),
                      fontsize=7.6, fontweight="bold", color="#dc2626")
        ax_p.annotate(f"End: {sk_r_m[vr][-1]:+.1f}%", xy=(ks[vr][-1], sk_r_m[vr][-1]),
                      xytext=(ks[vr][-1] - (8.0 if T == 55 else 2.8), sk_r_m[vr][-1] + dy_r),
                      fontsize=7.6, fontweight="bold", color="#2563eb")

    fig.suptitle("Closed-Loop Controller Internals Over Time (sat = 1, c = 0.75, M = 128; 5-Seed Mean ± SE)",
                 fontsize=12.0, fontweight="bold", y=0.985)
    plt.subplots_adjust(top=0.925, bottom=0.06, left=0.065, right=0.985)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the five-seed tables and figures from experiment logs.")
    parser.add_argument("--results-dir", type=Path, default=REFERENCE_RUNS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    p121 = collect_5seed("P121", args.results_dir)
    s16 = collect_5seed("s16", args.results_dir)
    print_5seed_table("P1.2.1 (55 Blocks, Real-Drive) — Complete 5-Seed Master Comparison (sat=1, c=0.75, M=128)", p121)
    print_5seed_table("s16 (16 Blocks, Dwell-Skewed) — Complete 5-Seed Master Comparison (sat=1, c=0.75, M=128)", s16)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_fig47_comparison(p121, s16, args.output_dir / "fig47_main_5seed_c0p75_comparison.png")
    plot_trajectories(p121, "P121", args.output_dir / "fig48_c0p75_5seed_p121_trajectories.png")
    plot_fig49_internals_5seed(p121, s16, args.output_dir / "fig49_c0p75_5seed_controller_internals.png")
    plot_trajectories(s16, "s16", args.output_dir / "fig50_c0p75_5seed_s16_trajectories.png")


if __name__ == "__main__":
    main()
