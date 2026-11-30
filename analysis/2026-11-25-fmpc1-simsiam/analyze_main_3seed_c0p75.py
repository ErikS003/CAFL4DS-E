"""Complete 3-Seed Analysis & Publication Figures for Streamlined `sat = 1, c = 0.75, M = 128` Suite:
  - Exact 3-seed (Seeds 1-3) Master Tables for P1.2.1 and s16 across the 6 distilled arms:
      1. Full Pass (0% Replay)
      2. Full Pass + 50% Uniform Replay
      3. Ours w/o Health (Feedforward, sat=1, c=0.75, M=128)
      4. Ours (Health-Guided, sat=1, c=0.75, M=128)
      5. IID Shuffled (Update-Matched Oracle)
      6. IID Shuffled (Compute-Matched Oracle)
  - Exact 3-seed Strictly-Online Live Ridge RMSE & MAE Skill vs. Persistence (P1.2.1 & s16).
  - Generates:
      fig42_main_3seed_c0p75_comparison.png
      fig43_c0p75_p121_trajectories.png
      fig44_c0p75_controller_internals_online.png
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

BASE = Path(__file__).resolve().parent
RES = BASE / "results"
FIN = RES / "t4_final_5seed"
ABC = FIN / "ablations_abc"
MAIN = FIN / "main_3seed_c0p75"
FIGS = BASE / "figures"

SEEDS = (1, 2, 3)
ACTIONS = (0, 4, 8, 12, 16, 24, 32)


def load_run(main_p: Path, ft_p: Path | None, *, zref_mode: str, is_r5: bool, is_s16: bool) -> dict:
    d = json.loads(main_p.read_text(encoding="utf-8"))
    rows = d["rows"]
    e = rows[-1]
    h, pr = e["health"], e["probes"]
    n_upd = float(e["cum_updates"])
    n_act = sum(1 for r in rows[1:] if int(r.get("updates", r.get("action", {}).get("updates", 0))) > 0)

    if zref_mode == "none":
        z_s, flt_s = 0.0, 0.1
    else:  # m128
        z_s = 5.7 if is_s16 else 20.2
        flt_s = 0.4 if is_s16 else 1.4
    mon_s = (n_act * 3.35 / 9.0) if is_r5 else 0.0
    e2e_min = (n_upd * 0.715 + z_s + flt_s + mon_s) / 60.0

    if ft_p is not None:
        df = json.loads(ft_p.read_text(encoding="utf-8"))
        ft0 = float(df["init_finetune20"]["mean_finetune20"]) * 100.0
        ft1 = float(df["endpoint_finetune20"]["mean_finetune20"]) * 100.0
    else:
        ft0 = float(d["init_finetune20"]["mean_finetune20"]) * 100.0
        ft1 = float(d["endpoint_finetune20"]["mean_finetune20"]) * 100.0

    # Per-block trajectories
    blocks = np.array([r["block"] for r in rows], dtype=int)
    cka_all = np.array([float(r["health"]["cka_drift"]) for r in rows], dtype=float)
    cr_all = np.array([float(r["health"]["centered_rank"]) for r in rows], dtype=float)
    upd = np.array([0.0] + [float(r.get("updates", r.get("action", {}).get("updates", 0))) for r in rows[1:]], dtype=float)
    loss = np.full(len(rows), np.nan, dtype=float)
    for i, r in enumerate(rows[1:], 1):
        ml = r.get("mean_loss", None)
        if ml is not None and upd[i] > 0:
            loss[i] = float(ml)

    probe_idx = [0] + [i for i, r in enumerate(rows) if i > 0 and r.get("probes_fresh")]
    probe_blks = np.array([rows[i]["block"] for i in probe_idx], dtype=int)
    knn_t = np.array([float(rows[i]["probes"]["mean_knn"]) * 100.0 for i in probe_idx], dtype=float)
    lin_t = np.array([float(rows[i]["probes"]["mean_linear"]) * 100.0 for i in probe_idx], dtype=float)
    cka_p = np.array([float(rows[i]["health"]["cka_drift"]) for i in probe_idx], dtype=float)
    cr_p = np.array([float(rows[i]["health"]["centered_rank"]) for i in probe_idx], dtype=float)
    health_dense = (len(rows) > 2 and abs(cka_all[1] - cka_all[0]) > 1e-9)

    return {
        "raw": d,
        "upd": n_upd, "e2e_min": e2e_min, "n_act": n_act,
        "cRank": float(h["centered_rank"]), "cka": float(h["cka_drift"]),
        "lin": float(pr["mean_linear"]) * 100.0,
        "knn": float(pr["mean_knn"]) * 100.0,
        "ft0": ft0, "ft20": ft1, "ftd": ft1 - ft0,
        "ridge_skill": d.get("summary", {}).get("ridge_online_skill", {}),
        "blocks": blocks, "probe_blks": probe_blks,
        "cka_all": cka_all, "cr_all": cr_all, "cka_p": cka_p, "cr_p": cr_p,
        "health_dense": health_dense, "upd_t": upd, "loss_t": loss,
        "knn_t": knn_t, "lin_t": lin_t,
    }


def collect_stream(stream_tag: str) -> dict[str, list[dict]]:
    is_s16 = (stream_tag == "s16")
    fold = "s16" if is_s16 else "p121"
    specs = [
        ("Full Pass (0% Replay)", "none", False,
         lambda s: (
             (RES / "seed1/phase1/accept_all.json" if s == 1 else RES / f"seed{s}/ablation/accept_all.json",
              RES / f"seed{s}/ft20/accept_all.json")
             if is_s16 else
             (RES / f"p121-seed{s}/fmpc3/accept_all_1747.json", RES / f"p121-seed{s}/ft20/accept_all_1747.json")
         )),
        ("Full Pass + 50% Replay", "none", False,
         lambda s: (MAIN / f"{fold}_s{s}/full_replay50.json", None)),
        ("Ours w/o Health (c=0.75)", "m128", False,
         lambda s: (ABC / f"{fold}_s{s}/r4_nosat_c0p75.json", None)),
        ("Ours: Health-Guided (c=0.75)", "m128", True,
         lambda s: (ABC / f"{fold}_s{s}/r5_nosat_c0p75.json", None)),
        ("IID Shuffled (Upd-Matched)", "none", False,
         lambda s: (MAIN / f"{fold}_s{s}/iid_upd_match.json", None)),
        ("IID Shuffled (Comp-Matched)", "none", False,
         lambda s: (MAIN / f"{fold}_s{s}/iid_comp_match.json", None)),
    ]
    out: dict[str, list[dict]] = {}
    for name, zm, is5, fn in specs:
        out[name] = [load_run(*fn(s), zref_mode=zm, is_r5=is5, is_s16=is_s16) for s in SEEDS]
    return out


def print_stream_table(title: str, data: dict[str, list[dict]]) -> None:
    print(f"\n{'='*128}")
    print(f"  {title}")
    print(f"{'='*128}")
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
    print("\n  Paired Deltas: Ours vs. Baselines (3 Seeds):")
    for bname in ["Full Pass (0% Replay)", "Full Pass + 50% Replay", "Ours w/o Health (c=0.75)",
                  "IID Shuffled (Upd-Matched)", "IID Shuffled (Comp-Matched)"]:
        base = data[bname]
        parts = []
        for k, lbl, higher in [("upd","Upd",False), ("cRank","cR",True), ("cka","CKA",False), ("lin","Lin",True), ("knn","kNN",True), ("ft20","FT20",True)]:
            diff = np.array([o[k] - b[k] for o, b in zip(ours, base)])
            wins = int(np.sum(diff > 0) if higher else np.sum(diff < 0))
            parts.append(f"{lbl}={np.mean(diff):+.2f}({wins}/3)")
        print(f"    vs {bname:28s}: " + " | ".join(parts))

    print("\n  Strictly Online Live Ridge Forecast Skill Over Persistence (3 Seeds):")
    for mk, mlbl in [("cka_drift", "CKA Drift"), ("centered_rank", "Centered RankMe")]:
        rms = [r["ridge_skill"][mk]["rmse_skill_pct"] for r in ours]
        mas = [r["ridge_skill"][mk]["mae_skill_pct"] for r in ours]
        rm_m = [r["ridge_skill"][mk]["rmse_model"] for r in ours]
        rm_p = [r["ridge_skill"][mk]["rmse_persistence"] for r in ours]
        _, pval = stats.ttest_rel(rm_m, rm_p)
        print(
            f"    {mlbl:16s}: RMSE_m={np.mean(rm_m):.4f} vs Pers={np.mean(rm_p):.4f} | "
            f"RMSE Skill={np.mean(rms):+.1f}±{np.std(rms, ddof=1):.1f}% (per-seed {[round(x,1) for x in rms]}) | "
            f"MAE Skill={np.mean(mas):+.1f}±{np.std(mas, ddof=1):.1f}% | p={pval:.4f}"
        )


def agg_arr(runs: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    return mean_and_se(np.vstack([run[key] for run in runs]))


def mean_and_se(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    present = ~np.isnan(values)
    count = present.sum(axis=0)
    mean = np.divide(
        np.nansum(values, axis=0), count, out=np.full(count.shape, np.nan), where=count > 0
    )
    sum_squares = np.nansum((values - mean) ** 2, axis=0)
    se = np.sqrt(np.divide(sum_squares, count * (count - 1), out=np.zeros(count.shape), where=count > 1))
    return mean, se


def decompose_r5_run(run: dict) -> dict[str, np.ndarray]:
    rows = run["raw"]["rows"]
    T = len(rows) - 1
    a_r5 = np.zeros(T)
    a_r4_cf = np.zeros(T)
    rl = np.zeros(T)
    cu = np.zeros(T)
    rr_cka = np.zeros(T)
    rr_cr = np.zeros(T)
    rr_cf = np.zeros(T)
    j_tot = np.zeros(T)

    # Online predictor vs persistence per block
    pred_cka = np.full(T, np.nan)
    real_cka = np.full(T, np.nan)
    pred_cr = np.full(T, np.nan)
    real_cr = np.full(T, np.nan)
    cum_skill_cka = np.full(T, np.nan)
    cum_skill_cr = np.full(T, np.nan)
    sq_m_cka, sq_p_cka = [], []
    sq_m_cr, sq_p_cr = [], []

    for idx in range(T):
        r = rows[idx + 1]
        a = int(r["updates"])
        a_r5[idx] = a
        info = float(r["telemetry"]["info_density"])
        fref = float(r["mpc_info"]["fresh_ref_info"])
        rho = min(1.4, info / max(1e-12, fref))
        buf_prev = int(rows[idx]["buffer"]["size"])
        m_buf = 0.78 if buf_prev < 64 else 1.15

        best_a4, best_j4 = 0, 0.0
        for ac in ACTIONS[1:]:
            j4 = 1.45 * ((ac / 12.0) ** 0.70) * rho * m_buf - 0.75 * (ac / 12.0)
            if j4 > best_j4:
                best_j4, best_a4 = j4, ac
        a_r4_cf[idx] = best_a4

        if a > 0:
            rl[idx] = 1.45 * ((a / 12.0) ** 0.70) * rho * m_buf
            cu[idx] = 0.75 * (a / 12.0)
            fc = r["forecast"]
            pc = float(fc["pred"]["cka_drift"])
            pr = float(fc["pred"]["centered_rank"])
            rc = float(fc["real"]["cka_drift"])
            rr_val = float(fc["real"]["centered_rank"])

            d_cka = max(0.0, pc) / 0.035
            d_cr = pr / 3.0
            rr_cka[idx] = -0.45 * (d_cka + 0.35 * (d_cka ** 2))
            rr_cr[idx] = 0.25 * d_cr
            j_tot[idx] = rl[idx] - cu[idx] + rr_cka[idx] + rr_cr[idx]

            scale = best_a4 / a
            d_cka4 = max(0.0, pc * scale) / 0.035
            d_cr4 = (pr * scale) / 3.0
            rr_cf[idx] = -0.45 * (d_cka4 + 0.35 * (d_cka4 ** 2)) + 0.25 * d_cr4

            pred_cka[idx], real_cka[idx] = pc, rc
            pred_cr[idx], real_cr[idx] = pr, rr_val
            sq_m_cka.append((pc - rc) ** 2)
            sq_p_cka.append(rc ** 2)
            sq_m_cr.append((pr - rr_val) ** 2)
            sq_p_cr.append(rr_val ** 2)

        if sq_p_cka:
            rm = np.sqrt(np.mean(sq_m_cka))
            rp = np.sqrt(np.mean(sq_p_cka))
            cum_skill_cka[idx] = 100.0 * (1.0 - rm / max(1e-12, rp))
            rm2 = np.sqrt(np.mean(sq_m_cr))
            rp2 = np.sqrt(np.mean(sq_p_cr))
            cum_skill_cr[idx] = 100.0 * (1.0 - rm2 / max(1e-12, rp2))

    return {
        "a_r5": a_r5, "a_r4_cf": a_r4_cf,
        "rl": rl, "neg_cu": -cu, "rr_cka": rr_cka, "rr_cr": rr_cr,
        "rr_tot": rr_cka + rr_cr, "rr_cf": rr_cf, "j_tot": j_tot,
        "pred_cka": pred_cka, "real_cka": real_cka,
        "pred_cr": pred_cr, "real_cr": real_cr,
        "cum_skill_cka": cum_skill_cka, "cum_skill_cr": cum_skill_cr,
    }


def plot_fig42_comparison(p121: dict[str, list[dict]], s16: dict[str, list[dict]]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.4,
        "axes.titlesize": 9.6, "axes.titleweight": "bold",
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
        "axes.spines.top": False, "axes.spines.right": False,
    })
    arms = [
        ("Full Pass (0% Replay)",       "Full\n(0% Rep)",   "#64748b"),
        ("Full Pass + 50% Replay",      "Full\n(+50% Rep)", "#94a3b8"),
        ("Ours w/o Health (c=0.75)",    "Ours w/o\nHealth", "#e67e22"),
        ("Ours: Health-Guided (c=0.75)","Ours\n(Health)",   "#c62828"),
        ("IID Shuffled (Upd-Matched)",  "IID\n(Upd)",       "#2563eb"),
        ("IID Shuffled (Comp-Matched)", "IID\n(Comp)",      "#0ea5e9"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.6), dpi=220)
    metrics = [
        ("ft20", "20-Step Fine-Tune FT20 (%) ↑", True),
        ("lin",  "Non-Frozen Linear Probe (%) ↑", True),
        ("knn",  "Cosine kNN (%) ↑", True),
        ("cRank","Centered RankMe (cRank) ↑", False),
    ]
    for row_i, (st_lbl, data) in enumerate([("P1.2.1 (55-Block Real-Drive)", p121), ("s16 (16-Block Dwell-Skewed)", s16)]):
        s0_ft = float(np.mean([r["ft0"] for r in data["Ours: Health-Guided (c=0.75)"]]))
        s0_ln = float(np.mean([r["lin_t"][0] for r in data["Ours: Health-Guided (c=0.75)"]]))
        s0_kn = float(np.mean([r["knn_t"][0] for r in data["Ours: Health-Guided (c=0.75)"]]))
        s0_map = {"ft20": s0_ft, "lin": s0_ln, "knn": s0_kn}

        x = np.arange(len(arms))
        for col_i, (mk, mtitle, show_s0) in enumerate(metrics):
            ax = axes[row_i, col_i]
            means = [float(np.mean([r[mk] for r in data[a[0]]])) for a in arms]
            ses = [float(np.std([r[mk] for r in data[a[0]]], ddof=1) / np.sqrt(len(SEEDS))) for a in arms]
            cols = [a[2] for a in arms]
            bars = ax.bar(x, means, yerr=ses, capsize=3.5, width=0.66, color=cols, edgecolor="#1e293b", linewidth=0.7, zorder=3)
            # Highlight Ours bar border & divide Streaming vs IID Oracle
            bars[3].set_linewidth(1.8)
            ax.axvline(3.5, color="#475569", ls="--", lw=1.0, alpha=0.7, zorder=2)
            if show_s0:
                ax.axhline(s0_map[mk], color="#334155", ls=":", lw=1.1, zorder=2)

            lo = min(m - s for m, s in zip(means, ses))
            hi = max(m + s for m, s in zip(means, ses))
            pad = max(1.2, (hi - lo) * 0.25) if mk != "cRank" else (hi - lo) * 0.22
            ax.set_ylim(max(0, lo - pad * 0.8), hi + pad * 1.15)
            for xi, (m, s) in enumerate(zip(means, ses)):
                fmt = f"{m:.1f}" if mk == "cRank" else f"{m:.2f}"
                ax.text(xi, m + s + pad * 0.12, fmt, ha="center", va="bottom",
                        fontsize=7.3, fontweight="bold" if xi == 3 else "normal", color="#0f172a")
            ax.set_xticks(x)
            ax.set_xticklabels([a[1] for a in arms], fontsize=7.2)
            if row_i == 0:
                ax.set_title(mtitle)
            if col_i == 0:
                ax.set_ylabel(f"{st_lbl}\nScore")
            # Annotate Streaming | IID Oracle split on top row
            if row_i == 0 and col_i == 0:
                ax.text(1.5, hi + pad * 0.92, "Causal Streaming", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#334155")
                ax.text(4.5, hi + pad * 0.92, "IID Oracle", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#1d4ed8")

    fig.suptitle("Distilled 3-Seed Main Comparison (sat = 1, c = 0.75, M = 128): Streaming Baselines vs. Ours vs. Non-Causal IID Oracles",
                 fontsize=11.8, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out = FIGS / "fig42_main_3seed_c0p75_comparison.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


def plot_fig43_p121_trajectories(p121: dict[str, list[dict]]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.4,
        "axes.titlesize": 9.6, "axes.titleweight": "bold",
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
        "axes.spines.top": False, "axes.spines.right": False,
    })
    arm_styles = [
        ("Ours: Health-Guided (c=0.75)", "#c62828", "-",  "o"),
        ("Ours w/o Health (c=0.75)",     "#e67e22", "--", "s"),
        ("Full Pass + 50% Replay",       "#64748b", "-.", "^"),
        ("Full Pass (0% Replay)",        "#334155", ":",  "D"),
        ("IID Shuffled (Upd-Matched)",   "#2563eb", "--", "v"),
    ]
    shades = [
        (0.5, 11.5, "#fef9c3", "Day · Clear"),
        (11.5, 26.5, "#dbeafe", "Day · Overcast / Rain / Snow"),
        (26.5, 30.5, "#fed7aa", "Dusk"),
        (30.5, 55.5, "#cbd5e1", "Extended Night Eras (Clear / Rain / Snow)"),
    ]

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

    s0_knn = float(np.mean([r["knn_t"][0] for r in p121["Ours: Health-Guided (c=0.75)"]]))
    s0_lin = float(np.mean([r["lin_t"][0] for r in p121["Ours: Health-Guided (c=0.75)"]]))
    s0_ft  = float(np.mean([r["ft0"] for r in p121["Ours: Health-Guided (c=0.75)"]]))
    ax_knn.axhline(s0_knn, color="#64748b", ls=":", lw=1.1)
    ax_lin.axhline(s0_lin, color="#64748b", ls=":", lw=1.1)
    ax_ft.axhline(s0_ft, color="#64748b", ls=":", lw=1.1)

    jits = [-1.6, -0.8, 0.0, 0.8, 1.6]
    for idx_a, (name, col, ls, mk) in enumerate(arm_styles):
        runs = p121[name]
        blks = runs[0]["blocks"]
        pblks = runs[0]["probe_blks"]
        lw = 2.2 if "Health-Guided" in name else 1.5
        zo = 5 if "Health-Guided" in name else 3
        ms = 4.5 if "Health-Guided" in name else 3.5

        m, se = agg_arr(runs, "knn_t")
        ax_knn.plot(pblks, m, color=col, ls=ls, lw=lw, marker=mk, ms=ms, label=name, zorder=zo)
        ax_knn.fill_between(pblks, m - se, m + se, color=col, alpha=0.12, lw=0, zorder=zo - 1)

        m, se = agg_arr(runs, "lin_t")
        ax_lin.plot(pblks, m, color=col, ls=ls, lw=lw, marker=mk, ms=ms, zorder=zo)
        ax_lin.fill_between(pblks, m - se, m + se, color=col, alpha=0.12, lw=0, zorder=zo - 1)

        ft0_m = float(np.mean([r["ft0"] for r in runs]))
        ft1_v = [r["ft20"] for r in runs]
        ft1_m, ft1_se = float(np.mean(ft1_v)), float(np.std(ft1_v, ddof=1) / np.sqrt(len(ft1_v)))
        jit = jits[idx_a]
        ax_ft.plot([0, 55 + jit], [ft0_m, ft1_m], color=col, ls="--", lw=1.2, alpha=0.75, zorder=zo)
        ax_ft.errorbar([55 + jit], [ft1_m], yerr=[ft1_se], fmt=mk, color=col, ms=ms + 1.8, capsize=3.2, elinewidth=1.3, zorder=zo + 1)

        if runs[0]["health_dense"]:
            m, se = agg_arr(runs, "cka_all")
            ax_cka.plot(blks, m, color=col, ls=ls, lw=lw, zorder=zo)
            ax_cka.fill_between(blks, m - se, m + se, color=col, alpha=0.12, lw=0, zorder=zo - 1)
            m, se = agg_arr(runs, "cr_all")
            ax_cr.plot(blks, m, color=col, ls=ls, lw=lw, zorder=zo)
            ax_cr.fill_between(blks, m - se, m + se, color=col, alpha=0.12, lw=0, zorder=zo - 1)
        else:
            m, se = agg_arr(runs, "cka_p")
            ax_cka.plot(pblks, m, color=col, ls=ls, lw=lw, marker=mk, ms=3.2, zorder=zo)
            ax_cka.fill_between(pblks, m - se, m + se, color=col, alpha=0.12, lw=0, zorder=zo - 1)
            m, se = agg_arr(runs, "cr_p")
            ax_cr.plot(pblks, m, color=col, ls=ls, lw=lw, marker=mk, ms=3.2, zorder=zo)
            ax_cr.fill_between(pblks, m - se, m + se, color=col, alpha=0.12, lw=0, zorder=zo - 1)

        m, se = agg_arr(runs, "loss_t")
        v = ~np.isnan(m)
        ax_ssl.plot(blks[v], m[v], color=col, ls=ls, lw=lw, zorder=zo)
        ax_ssl.fill_between(blks[v], (m - se)[v], (m + se)[v], color=col, alpha=0.10, lw=0, zorder=zo - 1)

        m, se = agg_arr(runs, "upd_t")
        ax_upd.step(blks[1:], m[1:], where="mid", color=col, ls=ls, lw=lw, zorder=zo)
        ax_upd.fill_between(blks[1:], (m - se)[1:], (m + se)[1:], step="mid", color=col, alpha=0.10, lw=0, zorder=zo - 1)

    ax_knn.set_title("Cosine kNN (%) ↑"); ax_knn.set_ylabel("5-Task Mean (%)")
    ax_lin.set_title("Non-Frozen Linear Probe (%) ↑"); ax_lin.set_ylabel("5-Task Mean (%)")
    ax_ft.set_title("20-Step Fine-Tuning FT20 (%) ↑"); ax_ft.set_ylabel("5-Task Mean (%)")
    ax_ft.text(0.03, 0.04, "FT20 evaluated at Block 0 & endpoint\n(3-seed Mean ± SE)",
               transform=ax_ft.transAxes, ha="left", va="bottom", fontsize=7.0, style="italic", color="#475569",
               bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#cbd5e1", lw=0.6))
    ax_cka.set_title("CKA Drift from Step-0 ↓"); ax_cka.set_ylabel("1 − LinearCKA")
    ax_cr.set_title("Centered RankMe (cRank) ↑"); ax_cr.set_ylabel("Effective Spectral Rank")
    ax_ssl.set_title("SimSiam SSL Loss (Active Blocks)"); ax_ssl.set_ylabel("Negative Cosine Sim.")
    ax_upd.set_title("Per-Block Gradient Updates Selected (a_k) — Zero Open-Loop Taper (sat = 1, c = 0.75)")
    ax_upd.set_ylabel("Updates / Block"); ax_upd.set_xlabel("Macro-Block k (P1.2.1 — 55 Blocks)")
    ax_upd.set_ylim(-1.8, 39.5); ax_upd.set_yticks([0, 4, 8, 12, 16, 24, 32])

    for ax in [ax_knn, ax_lin, ax_cka, ax_cr, ax_ssl]:
        ax.set_xlabel("Macro-Block k"); ax.set_xlim(-0.5, 55.8)
    ax_ft.set_xlabel("Macro-Block k"); ax_ft.set_xlim(-1.5, 59.5)
    ax_upd.set_xlim(0.4, 55.6)
    for x0, x1, _, lbl in shades:
        ax_upd.text(0.5 * (x0 + x1), 37.8, lbl, ha="center", va="top", fontsize=7.6, fontweight="bold", color="#334155")

    handles, labels = ax_knn.get_legend_handles_labels()
    handles.append(plt.Line2D([0], [0], color="#64748b", ls=":", lw=1.2))
    labels.append("Step-0 Frozen DINO")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.962), ncol=3, frameon=True, edgecolor="#cbd5e1", fontsize=8.3)
    fig.suptitle("P1.2.1 Learning Trajectories (sat = 1, c = 0.75, M = 128; 3-Seed Mean ± SE)", fontsize=12.0, fontweight="bold", y=0.992)
    plt.subplots_adjust(top=0.875, bottom=0.068, left=0.062, right=0.985)
    out = FIGS / "fig43_c0p75_p121_trajectories.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


def plot_fig44_internals(p121: dict[str, list[dict]], s16: dict[str, list[dict]]) -> None:
    """3-row x 2-col (Left: P1.2.1, Right: s16) Controller Internals over Time (3-Seed Mean ± SE):
      Row 1: Actions Taken (Ours a_k vs Counterfactual Feedforward a_R4*)
      Row 2: Exact 3-Piece Reward Decomposition (R_learn, -C_upd, R_rate [CKA + cRank], & counterfactual R_rate@a_R4*)
      Row 3: Strictly Online Predictor vs. Persistence Over Time (Cumulative Online RMSE Skill %)
    """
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
        decs = [decompose_r5_run(r) for r in runs]
        ks = np.arange(1, T + 1)

        def m_se(k: str) -> tuple[np.ndarray, np.ndarray]:
            arr = np.vstack([d[k] for d in decs])
            with np.errstate(all="ignore"):
                m = np.nanmean(arr, axis=0)
                n = np.sum(~np.isnan(arr), axis=0)
                se = np.where(n > 1, np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1)), 0.0)
            return m, se

        ax_a, ax_r, ax_p = axes[0, col_i], axes[1, col_i], axes[2, col_i]
        for ax in (ax_a, ax_r, ax_p):
            for x0, x1, c_sh, _ in shades:
                ax.axvspan(x0, x1, color=c_sh, alpha=0.15, lw=0, zorder=0)
            ax.set_xlim(0.4, T + 0.6)

        # Row 1: Actions Taken
        m5, se5 = m_se("a_r5")
        m4, se4 = m_se("a_r4_cf")
        ax_a.step(ks, m4, where="mid", color="#e67e22", ls="--", lw=1.6, label="Counterfactual Feedforward a* (R_rate = 0)")
        ax_a.step(ks, m5, where="mid", color="#c62828", ls="-",  lw=2.2, label="Chosen Action a_k (Ours, Health-Guided)")
        ax_a.fill_between(ks, m5 - se5, m5 + se5, step="mid", color="#c62828", alpha=0.14, lw=0)
        ax_a.set_ylim(-1.8, 39.5)
        ax_a.set_yticks([0, 4, 8, 12, 16, 24, 32])
        ax_a.set_title(f"{st_lbl} — Actions Selected Over Time")
        if col_i == 0:
            ax_a.set_ylabel("Updates / Block (a_k)")
            ax_a.legend(loc="lower left", fontsize=7.6, framealpha=0.92)
        for x0, x1, _, lbl in shades:
            ax_a.text(0.5 * (x0 + x1), 37.8, lbl, ha="center", va="top", fontsize=7.4, fontweight="bold", color="#334155")

        # Row 2: 3-Piece Reward Decomposition
        rl_m, _ = m_se("rl")
        cu_m, _ = m_se("neg_cu")
        rc_m, _ = m_se("rr_cka")
        rk_m, _ = m_se("rr_cr")
        rt_m, _ = m_se("rr_tot")
        rf_m, _ = m_se("rr_cf")
        jt_m, _ = m_se("j_tot")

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

        # Row 3: Online Predictor vs Persistence (Cumulative Online RMSE Skill %)
        sk_c_m, sk_c_se = m_se("cum_skill_cka")
        sk_r_m, sk_r_se = m_se("cum_skill_cr")
        ax_p.axhline(0.0, color="#334155", ls="--", lw=1.1, label="Persistence Baseline (0% Skill)")
        vc = ~np.isnan(sk_c_m)
        vr = ~np.isnan(sk_r_m)
        ax_p.plot(ks[vc], sk_c_m[vc], color="#dc2626", lw=2.0, marker="o", ms=2.8, label="Live Ridge CKA Drift RMSE Skill (%)")
        ax_p.fill_between(ks[vc], (sk_c_m - sk_c_se)[vc], (sk_c_m + sk_c_se)[vc], color="#dc2626", alpha=0.14, lw=0)
        ax_p.plot(ks[vr], sk_r_m[vr], color="#2563eb", lw=2.0, marker="s", ms=2.8, label="Live Ridge Centered RankMe RMSE Skill (%)")
        ax_p.fill_between(ks[vr], (sk_r_m - sk_r_se)[vr], (sk_r_m + sk_r_se)[vr], color="#2563eb", alpha=0.14, lw=0)
        ax_p.set_title(f"{st_lbl.split(' (')[0]} — Online Predictor vs. Persistence (Cumul. RMSE Skill %)")
        ax_p.set_xlabel("Macro-Block k")
        if col_i == 0:
            ax_p.set_ylabel("Cumulative RMSE Skill (%) ↑")
            ax_p.legend(loc="upper right", fontsize=7.4, framealpha=0.92)
        # Annotate final cumulative skill cleanly (separated vertically so no overlap)
        dy_c = -6.0 if T == 55 else 5.5
        dy_r = 5.5 if T == 55 else 6.0
        ax_p.annotate(f"End: {sk_c_m[vc][-1]:+.1f}%", xy=(ks[vc][-1], sk_c_m[vc][-1]),
                      xytext=(ks[vc][-1] - (8.0 if T == 55 else 2.8), sk_c_m[vc][-1] + dy_c),
                      fontsize=7.6, fontweight="bold", color="#dc2626")
        ax_p.annotate(f"End: {sk_r_m[vr][-1]:+.1f}%", xy=(ks[vr][-1], sk_r_m[vr][-1]),
                      xytext=(ks[vr][-1] - (8.0 if T == 55 else 2.8), sk_r_m[vr][-1] + dy_r),
                      fontsize=7.6, fontweight="bold", color="#2563eb")

    fig.suptitle("Closed-Loop Controller Internals Over Time (sat = 1, c = 0.75, M = 128; 3-Seed Mean ± SE)",
                 fontsize=12.0, fontweight="bold", y=0.985)
    plt.subplots_adjust(top=0.925, bottom=0.06, left=0.065, right=0.985)
    out = FIGS / "fig44_c0p75_controller_internals_online.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    p121 = collect_stream("P121")
    s16 = collect_stream("s16")
    print_stream_table("P1.2.1 (55 Blocks, Real-Drive) — Complete 3-Seed Main Comparison (sat=1, c=0.75, M=128)", p121)
    print_stream_table("s16 (16 Blocks, Dwell-Skewed) — Complete 3-Seed Main Comparison (sat=1, c=0.75, M=128)", s16)
    plot_fig42_comparison(p121, s16)
    plot_fig43_p121_trajectories(p121)
    plot_fig44_internals(p121, s16)


if __name__ == "__main__":
    main()
