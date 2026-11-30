"""Basic Uncontrolled Full-Stream Baseline (`accept_all_1747`) Across All 5 P1.2.1 Seeds.

Trains DINO-init SimSiam (lr=9e-5, layer_decay=0.75, wd=0.05 with no-decay protections) on 100% of
all 1,747 arriving minibatches (55,615 arrivals across 55 macro-blocks, 18 eras) in exact stream
arrival order — ZERO filtering, ZERO replay, ZERO MPC.

Reuses the exact saved `results/p121-seed{1..5}/stream.json` streams and exact same FMPC1Evaluator
(5-task AuditBank + 4x64 visual regime banks + 128-image disjoint health panel) so every comparison
against `FMPC-3 Drift-Rate MPC (~362)`, `Uniform Matched (~362)`, `Shuffled (~362)`, and
`Open-Loop Dedup (660)` is strictly apples-to-apples across all 5 seeds.

Disk footprint: < 1 MB total across all 5 seeds (zero .pt checkpoints).
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gc
from io import BytesIO
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np
import torch

import fmpc1_core as core
import run_fmpc1 as p12

SEEDS = (1, 2, 3, 4, 5)
SUMMARY_DIR = core.OUT_ROOT / "p121-5seed"
LIVE_NB = SUMMARY_DIR / "FMPC-3-P121-5Seed-Live.ipynb"
STATUS_PATH = SUMMARY_DIR / "accept_all_status.json"

ALL_ARMS = (
    ("closedloop_mpc_v3", "FMPC-3 Drift-Rate MPC (~362)", "#d62728", "-"),
    ("uniform_dedup_v3_matched", "FMPC-3 Uniform Matched (~362)", "#0f766e", "-."),
    ("shuffled_mpc_v3", "FMPC-3 Shuffled Control (~362)", "#b45309", "--"),
    ("openloop_dedup_res_660", "Open-Loop Dedup (660)", "#64748b", ":"),
    ("accept_all_1747", "Basic Full Pass (1,747, No Replay)", "#111827", "-"),
)


def receipt_path(seed: int, arm: str) -> Path:
    r = core.OUT_ROOT / f"p121-seed{seed}"
    if seed == 1 and arm == "openloop_dedup_res_660":
        return r / "fmpc2" / f"{arm}.json"
    return r / "fmpc3" / f"{arm}.json"


def publish_5arm_trajectories_nb(state: str, stage: str) -> None:
    """Refresh FMPC-3-P121-5Seed-Live.ipynb with all 5 arms (including accept_all_1747) & full trajectories."""
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    updated = datetime.now().astimezone().isoformat(timespec="seconds").replace("T", " ")

    raw: dict[int, dict[str, dict[str, Any]]] = {s: {} for s in SEEDS}
    for s in SEEDS:
        for arm, _, _, _ in ALL_ARMS:
            p = receipt_path(s, arm)
            if p.exists():
                raw[s][arm] = core.read_json(p)

    aa_done = sum(1 for s in SEEDS if "accept_all_1747" in raw[s])
    core.atomic_json(STATUS_PATH, {
        "state": state, "stage": stage, "updated": updated, "accept_all_seeds_done": f"{aa_done}/5",
    })

    probe_grid = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55], dtype=float)
    blk_grid = np.arange(56, dtype=float)

    def extract_probe(rows: list[dict[str, Any]], key: str, delta: bool = False) -> np.ndarray:
        fresh = [rows[0]] + [r for r in rows[1:] if r.get("probes_fresh", False)]
        xs = np.array([r["block"] for r in fresh], dtype=float)
        base = float(rows[0]["probes"][key]) if delta else 0.0
        ys = np.array([(float(r["probes"][key]) - base) * 100.0 for r in fresh], dtype=float)
        return np.interp(probe_grid, xs, ys)

    # Summary table
    tbl = [
        "| Arm (55-Block P1.2.1) | n | Upd | End cRank | End Nbr | End CKA | End regMin | End Lin (%) | End kNN (%) | Weather ΔLin | Weather ΔkNN | End Frz (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, lbl, _, _ in ALL_ARMS:
        vals = []
        for s in SEEDS:
            if arm not in raw[s]:
                continue
            rows = raw[s][arm]["rows"]
            e, p0 = rows[-1], rows[0]["probes"]
            h, p = e["health"], e["probes"]
            vals.append({
                "upd": float(e["cum_updates"]), "cR": float(h["centered_rank"]), "nb": float(h["neighbors"]),
                "cka": float(h["cka_drift"]), "rM": float(h["regime_margin_min"]),
                "lin": float(p["mean_linear"]) * 100.0, "knn": float(p["mean_knn"]) * 100.0,
                "wlin": (float(p["weather linear"]) - float(p0["weather linear"])) * 100.0,
                "wknn": (float(p["weather kNN"]) - float(p0["weather kNN"])) * 100.0,
                "frz": float(p["mean_frozen_linear"]) * 100.0,
            })
        if not vals:
            tbl.append(f"| {lbl} | 0 | – | – | – | – | – | – | – | – | – | – |")
            continue
        def ms(k: str, fmt: str = ".2f") -> str:
            a = np.array([v[k] for v in vals])
            return f"{a[0]:{fmt}}" if len(a) == 1 else f"{a.mean():{fmt}} ± {a.std(ddof=1):{fmt}}"
        tbl.append(
            f"| **{lbl}** | {len(vals)} | {ms('upd', '.0f')} | {ms('cR', '.1f')} | {ms('nb', '.3f')} | "
            f"{ms('cka', '.3f')} | {ms('rM', '.4f')} | {ms('lin')} | {ms('knn')} | "
            f"{ms('wlin', '+.2f')} | {ms('wknn', '+.2f')} | {ms('frz')} |"
        )

    # Full 2x3 trajectory figure (bold mean +/- 1 SD ribbon + faint individual seed traces)
    fig = Figure(figsize=(14.4, 7.8), layout="constrained")
    axes = fig.subplots(2, 3, sharex=True)
    panels = [
        (axes[0, 0], "upd", blk_grid, "Cumulative Gradient Updates", None, True),
        (axes[0, 1], "cRank", blk_grid, "Label-Free: Centered RankMe", 104.6, False),
        (axes[0, 2], "cka", blk_grid, "Label-Free: CKA Drift (Lower = More Stable)", 0.0, False),
        (axes[1, 0], "lin", probe_grid, "A Posteriori: 5-Task Mean Linear (%)", 61.88, False),
        (axes[1, 1], "knn", probe_grid, "A Posteriori: 5-Task Mean kNN (%)", 53.18, False),
        (axes[1, 2], "wlin", probe_grid, "A Posteriori: Weather Δ Linear vs Step-0 (pp)", 0.0, False),
    ]
    for ax, key, xs, title, ref_y, is_step in panels:
        ax.axvspan(30, 55, color="#1e293b", alpha=0.07, zorder=0, label="Night eras (30–55)")
        if ref_y is not None:
            ax.axhline(ref_y, color="black", linestyle=":", linewidth=1.0, alpha=0.6)
        for arm, lbl, col, ls in ALL_ARMS:
            lst = []
            for s in SEEDS:
                if arm not in raw[s]:
                    continue
                rows = raw[s][arm]["rows"]
                if key == "upd":
                    lst.append([float(r["cum_updates"]) for r in rows])
                elif key == "cRank":
                    lst.append([float(r["health"]["centered_rank"]) for r in rows])
                elif key == "cka":
                    lst.append([float(r["health"]["cka_drift"]) for r in rows])
                elif key == "lin":
                    lst.append(extract_probe(rows, "mean_linear", False).tolist())
                elif key == "knn":
                    lst.append(extract_probe(rows, "mean_knn", False).tolist())
                elif key == "wlin":
                    lst.append(extract_probe(rows, "weather linear", True).tolist())
            if not lst:
                continue
            arr = np.asarray(lst, dtype=float)
            my = arr.mean(axis=0)
            sy = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(my)
            for s_i in range(arr.shape[0]):
                if is_step:
                    ax.step(xs, arr[s_i], where="post", color=col, alpha=0.16, linewidth=0.8)
                else:
                    ax.plot(xs, arr[s_i], color=col, alpha=0.18, linewidth=0.85)
            lw = 2.4 if arm in ("closedloop_mpc_v3", "accept_all_1747") else 1.6
            if is_step:
                if arr.shape[0] > 1:
                    ax.fill_between(xs, my - sy, my + sy, step="post", color=col, alpha=0.13)
                ax.step(xs, my, where="post", color=col, linestyle=ls, linewidth=lw, label=lbl)
            else:
                if arr.shape[0] > 1:
                    ax.fill_between(xs, my - sy, my + sy, color=col, alpha=0.13)
                ax.plot(xs, my, color=col, linestyle=ls, linewidth=lw, marker="o" if len(xs) < 20 else None, markersize=2.8, label=lbl)
        ax.set_title(title, fontsize=10.3)
        ax.set_xlim(0, 55)
        ax.grid(alpha=0.25)
        if ax in axes[1]:
            ax.set_xlabel("Completed Macro-Blocks (55-Block P1.2.1 Drive)")

    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=7.6)
    fig.suptitle(f"5-Seed P1.2.1 Full Trajectories + Basic Full Pass (Accept-All: {aa_done}/5 Seeds)", fontsize=12.0)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=125)
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    md = (
        f"# FMPC-3 P1.2.1 — 5-Seed Trajectories Including Basic Full Pass (`accept_all_1747`)\n\n"
        f"**{state}** · {stage} · `accept_all_1747` completed: **{aa_done}/5** · Updated `{updated}`\n\n"
        + "\n".join(tbl) + "\n"
    )
    nb = {
        "cells": [
            {"cell_type": "markdown", "id": "summary", "metadata": {}, "source": [l + "\n" for l in md.splitlines()]},
            {
                "cell_type": "code", "id": "trajectories_5arm", "execution_count": 1, "metadata": {},
                "source": ["from IPython.display import Image, display\n# Updated automatically after each seed completes\n"],
                "outputs": [{"output_type": "display_data", "data": {"image/png": png_b64, "text/plain": ["<5-Seed P1.2.1 Trajectories>"]}, "metadata": {}}],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3 (.venv-gpu)", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    tmp = LIVE_NB.with_suffix(".tmp")
    tmp.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    os.replace(tmp, LIVE_NB)


def run_accept_all_seed(seed: int, *, publish_progress: bool = True) -> None:
    out_path = receipt_path(seed, "accept_all_1747")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"[Accept-All Seed {seed}] Already complete on disk — skipping.", flush=True)
        return

    print(f"\n==================== STARTING P1.2.1 ACCEPT-ALL (1,747 UPD) SEED {seed} ====================", flush=True)
    if publish_progress:
        publish_5arm_trajectories_nb("Running", f"Accept-All Seed {seed}/5 · Starting (0/55 blocks)")

    stream = core.read_json(core.OUT_ROOT / f"p121-seed{seed}" / "stream.json")
    n_blocks = len(stream["blocks"])
    t_s0 = perf_counter()

    with ThreadPoolExecutor(max_workers=8) as pool:
        loader = core.ImageLoader(pool, stream["image_names"])
        evaluator = core.FMPC1Evaluator(pool, stream, smoke=False)
        model, opt, scaler = core.build_simsiam_plant(lr=9e-5)

        init_h = evaluator.measure_health(model)
        init_p = evaluator.measure_probes(model)

        rows: list[dict[str, Any]] = [{
            "block": 0, "regime": -1, "mode": "init",
            "cum_updates": 0, "cum_train_s": 0.0, "cum_filter_s": 0.0, "cum_mpc_s": 0.0, "cum_monitor_s": 0.0,
            "health": init_h, "probes": init_p,
            "buffer": {"size": 0, "embed_centered_rank": 0.0, "regime_entropy": 0.0, "regime_counts": {}},
        }]

        cum_updates = 0
        cum_train_s = 0.0
        cum_monitor_s = 0.0
        aug_offset = 0 if seed == 1 else seed * 1_000_000

        for blk_info in stream["blocks"]:
            k = int(blk_info["block"])
            batches = blk_info["batches"]
            # Decode all images in this block once, then slice exact chronological minibatches
            flat_ids = [idx for b in batches for idx in b]
            all_imgs = loader.decode_uint8(flat_ids, jitter=False, seed=0)

            losses = []
            t_tr0 = perf_counter()
            pos = 0
            for b_i, b_ids in enumerate(batches):
                n_b = len(b_ids)
                batch_f = all_imgs[pos : pos + n_b].to(core.DEVICE, non_blocking=True).float().div_(255.0)
                pos += n_b
                lv, _ = core.e202a.train(model, opt, scaler, batch_f, 500_000 + aug_offset + k * 1000 + b_i, native=False)
                losses.append(lv)
            torch.cuda.synchronize()
            t_tr = perf_counter() - t_tr0
            del all_imgs

            cum_updates += len(batches)
            cum_train_s += t_tr

            t_m0 = perf_counter()
            h_now = evaluator.measure_health(model)
            cum_monitor_s += perf_counter() - t_m0

            do_probe = ((k + 1) % 5 == 0) or (k == n_blocks - 1)
            p_now = evaluator.measure_probes(model) if do_probe else rows[-1]["probes"]

            rows.append({
                "block": k + 1, "regime": blk_info["regime"], "mode": blk_info["mode"],
                "action": {"updates": len(batches), "replay": 0.0, "filter": "none"},
                "updates": len(batches), "cum_updates": cum_updates,
                "cum_train_s": cum_train_s, "cum_filter_s": 0.0, "cum_mpc_s": 0.0, "cum_monitor_s": cum_monitor_s,
                "mean_loss": float(np.mean(losses)),
                "buffer": {"size": 0, "embed_centered_rank": 0.0, "regime_entropy": 0.0, "regime_counts": {}},
                "health": h_now, "probes": p_now, "probes_fresh": do_probe,
            })

            if do_probe:
                print(
                    f"  [AA s{seed}] blk {k:02d} (R{blk_info['regime']:>2}) cum={cum_updates:4d} | "
                    f"cR={h_now['centered_rank']:5.1f} nb={h_now['neighbors']:.3f} cka={h_now['cka_drift']:.3f} rM={h_now['regime_margin_min']:.4f} | "
                    f"lin={p_now['mean_linear']*100:5.2f}% knn={p_now['mean_knn']*100:5.2f}% frz={p_now['mean_frozen_linear']*100:5.2f}% "
                    f"({(perf_counter()-t_s0)/60:.1f}m)",
                    flush=True,
                )

        del model, opt, scaler, loader, evaluator
        gc.collect()
        torch.cuda.empty_cache()

    summ = p12.summarize_phase1(rows)
    summ["total_monitor_s"] = cum_monitor_s
    summ["total_wall_s"] = perf_counter() - t_s0
    core.atomic_json(out_path, {
        "seed": seed, "arm": "accept_all_1747", "policy_mode": "accept_all",
        "summary": summ, "rows": rows,
    })
    print(f"[Accept-All Seed {seed}] Complete in {summ['total_wall_s']/60:.2f} min", flush=True)
    if publish_progress:
        publish_5arm_trajectories_nb("Running", f"Finished Accept-All Seed {seed}/5 ({summ['total_wall_s']/60:.1f} min)")


def main() -> None:
    core.set_determinism()
    torch.set_num_threads(1)
    t0 = perf_counter()
    for s in SEEDS:
        run_accept_all_seed(s)
    total_m = (perf_counter() - t0) / 60.0
    publish_5arm_trajectories_nb("Complete", f"All 5 seeds of Accept-All (1,747 upd) complete in {total_m:.1f} min")
    print(f"\nALL 5 P1.2.1 ACCEPT-ALL SEEDS COMPLETE in {total_m:.2f} min ({datetime.now().isoformat(timespec='seconds')})", flush=True)


if __name__ == "__main__":
    main()
