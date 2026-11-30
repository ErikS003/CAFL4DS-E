"""FMPC-3 5-Seed Confirmation on the 16-Block Dwell-Skewed Stream (s16, Seeds 1–5).

Tests whether closed-loop Drift-Rate MPC + DedupReservoirBuffer delivers statistically significant
timing, compute, health, and downstream gains when genuine monotonous dwells exist (7/16 blocks
are 64-scene jittered G3 dwells; 9/16 blocks are fresh across G3/G0/G1/G2).

5 Paired Arms per Seed (Seeds 1..5; Seed 1 reuses already-verified receipts):
  1. closedloop_mpc_v3        : FMPC-3 DriftRateHealthMPC + DedupReservoirBuffer (B_cap=192)
  2. uniform_dedup_v3_matched : Open-loop fixed rate matching exact B_mpc + DedupReservoirBuffer
  3. shuffled_mpc_v3          : Exact-histogram permutation of MPC's (a_k, r_k) + DedupReservoirBuffer
  4. openloop_dedup_res_192   : Full-cap open-loop fixed 12 upd/blk (B=192) + DedupReservoirBuffer
  5. uniform_replay50         : Full-cap naive Uniform Reservoir (B=192, no dedup filter)

Features:
  - Frozen Step-0 `z_ref` cached once per seed (~48 MB RAM) and ref encoder freed before training.
  - Exact aligned probe checkpoints {0, 2, 4, 6, 8, 10, 12, 14, 16} across all 5 seeds.
  - OpenMP-safe (single-threaded BLAS/OpenMP + closed-form NumPy Ridge).
  - Disk footprint: < 4 MB total across all 5 seeds (zero .pt checkpoints).
  - Live auto-updating trajectory notebook `results/s16-5seed/FMPC-3-S16-5Seed-Live.ipynb`
    refreshed atomically after every completed arm!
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
from scipy import stats
import torch

import fmpc1_core as core
import run_fmpc1 as p12
import run_fmpc2 as f2
import run_fmpc3 as f3
import run_fmpc3_p121_5seed as p5


SEEDS = (1, 2, 3, 4, 5)
PHASE2_DIR = core.OUT_ROOT / "seed1" / "phase2"
SUMMARY_DIR = core.OUT_ROOT / "s16-5seed"
LIVE_NB = SUMMARY_DIR / "FMPC-3-S16-5Seed-Live.ipynb"
STATUS_PATH = SUMMARY_DIR / "status.json"

ARM_ORDER = (
    ("closedloop_mpc_v3", "FMPC-3 Drift-Rate MPC", "#d62728", "-"),
    ("uniform_dedup_v3_matched", "FMPC-3 Uniform Matched", "#0f766e", "-."),
    ("shuffled_mpc_v3", "FMPC-3 Shuffled Control", "#b45309", "--"),
    ("openloop_dedup_res_192", "Open-Loop Dedup (192)", "#1f77b4", ":"),
    ("uniform_replay50", "Naive Uniform Replay (192)", "#2ca02c", ":"),
)


def seed_root(seed: int) -> Path:
    return core.OUT_ROOT / f"seed{seed}"


def arm_receipt_path(seed: int, arm: str) -> Path:
    root = seed_root(seed)
    if seed == 1:
        if arm == "uniform_replay50" and (root / "phase1" / f"{arm}.json").exists():
            return root / "phase1" / f"{arm}.json"
        if arm == "openloop_dedup_res_192" and (root / "fmpc2" / f"{arm}.json").exists():
            return root / "fmpc2" / f"{arm}.json"
    return root / "fmpc3" / f"{arm}.json"


def decode_s16_block(loader: core.ImageLoader, block_info: dict[str, Any], seed: int) -> torch.Tensor:
    """Decode one s16 block (with deterministic dwell jitter matching Seed 1 for seed==1)."""
    seed_offset = 0 if seed == 1 else seed * 100_000
    if not any(block_info["jittered"]):
        flat_ids = [idx for ids in block_info["batches"] for idx in ids]
        return loader.decode_uint8(flat_ids, jitter=False, seed=0)
    batches = [
        loader.decode_uint8(ids, jitter=jit, seed=20260000 + seed_offset + block_info["block"] * 1000 + b_i)
        for b_i, (ids, jit) in enumerate(zip(block_info["batches"], block_info["jittered"], strict=True))
    ]
    return torch.cat(batches, dim=0)


def collect_s16_5seed() -> dict[int, dict[str, dict[str, Any]]]:
    out: dict[int, dict[str, dict[str, Any]]] = {}
    for s in SEEDS:
        out[s] = {}
        for arm, _, _, _ in ARM_ORDER:
            p = arm_receipt_path(s, arm)
            if p.exists():
                out[s][arm] = core.read_json(p)
    return out


def publish_live_s16_notebook(state: str, stage: str) -> None:
    """Atomically publish the 5-seed s16 notebook with FULL 16-block trajectories + paired stats."""
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    updated = datetime.now().astimezone().isoformat(timespec="seconds").replace("T", " ")
    raw = collect_s16_5seed()

    n_done = sum(len(v) for v in raw.values())
    n_tot = len(SEEDS) * len(ARM_ORDER)
    full_seeds = [s for s in SEEDS if len(raw[s]) == len(ARM_ORDER)]
    core.atomic_json(STATUS_PATH, {
        "state": state,
        "stage": stage,
        "updated": updated,
        "arms_completed": f"{n_done}/{n_tot}",
        "full_seeds": full_seeds,
        "per_seed_completed": {str(s): list(raw[s].keys()) for s in SEEDS},
    })

    # Extract endpoint summaries
    def ep(d: dict[str, Any]) -> dict[str, float]:
        rows = d["rows"]
        fr = [r for r in rows[1:] if r.get("probes_fresh", True)]
        e, p0 = rows[-1], rows[0]["probes"]
        h, pr, b = e["health"], e["probes"], e["buffer"]
        return {
            "upd": float(e["cum_updates"]),
            "cRank": float(h["centered_rank"]),
            "nbr": float(h["neighbors"]),
            "cka": float(h["cka_drift"]),
            "regMin": float(h["regime_margin_min"]),
            "bufH": float(b["regime_entropy"]),
            "end_lin": float(pr["mean_linear"]) * 100.0,
            "mean_lin": float(np.mean([r["probes"]["mean_linear"] for r in fr])) * 100.0,
            "end_knn": float(pr["mean_knn"]) * 100.0,
            "mean_knn": float(np.mean([r["probes"]["mean_knn"] for r in fr])) * 100.0,
            "end_frz": float(pr["mean_frozen_linear"]) * 100.0,
            "weath_knn": (float(pr["weather kNN"]) - float(p0["weather kNN"])) * 100.0,
        }

    S = {s: {arm: ep(d) for arm, d in arms.items()} for s, arms in raw.items()}

    # 1. Aggregate mean +/- SD table
    agg_lines = [
        f"### 5-Seed s16 Dwell-Skewed Aggregate (Complete Seeds: `{full_seeds}` — {len(full_seeds)}/5)",
        "",
        "| Arm | n | Upd | End cRank | End Nbr | End CKA | End regMin | End bufH | End Lin (%) | End kNN (%) | End Frz (%) | Weath ΔkNN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, lbl, _, _ in ARM_ORDER:
        vals = [S[s][arm] for s in SEEDS if arm in S[s]]
        if not vals:
            agg_lines.append(f"| {lbl} | 0 | – | – | – | – | – | – | – | – | – | – |")
            continue
        def ms(k: str, fmt: str = ".2f") -> str:
            a = np.array([v[k] for v in vals])
            return f"{a[0]:{fmt}}" if len(a) == 1 else f"{a.mean():{fmt}} ± {a.std(ddof=1):{fmt}}"
        agg_lines.append(
            f"| **{lbl}** | {len(vals)} | {ms('upd', '.1f')} | {ms('cRank', '.1f')} | {ms('nbr', '.3f')} | "
            f"{ms('cka', '.3f')} | {ms('regMin', '.4f')} | {ms('bufH', '.3f')} | {ms('end_lin')} | "
            f"{ms('end_knn')} | {ms('end_frz')} | {ms('weath_knn', '+.2f')} |"
        )

    # 2. Paired deltas table (MPC minus each control across full_seeds)
    delta_lines = ["", "### Paired Differences Across Complete Seeds (FMPC-3 MPC minus Control)", ""]
    if full_seeds:
        delta_lines.append("| Comparison | n | Δ cRank | Δ CKA (neg=less drift) | Δ regMin | Δ End Lin (pp) | Δ End kNN (pp) | Δ Frz (pp) | Δ bufH |")
        delta_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ctrl, clbl in [
            ("shuffled_mpc_v3", "MPC − Shuffled (matched B)"),
            ("uniform_dedup_v3_matched", "MPC − Uniform Matched (matched B)"),
            ("openloop_dedup_res_192", "MPC − OpenLoop Dedup 192"),
            ("uniform_replay50", "MPC − Naive Uniform 192"),
        ]:
            def dms(k: str, fmt: str = "+.2f") -> str:
                a = np.array([S[s]["closedloop_mpc_v3"][k] - S[s][ctrl][k] for s in full_seeds])
                if len(a) == 1:
                    return f"{a[0]:{fmt}}"
                _, pv = stats.ttest_rel(
                    [S[s]["closedloop_mpc_v3"][k] for s in full_seeds],
                    [S[s][ctrl][k] for s in full_seeds],
                )
                return f"{a.mean():{fmt}} ± {a.std(ddof=1):.2f} (p={pv:.3f})"
            delta_lines.append(
                f"| **{clbl}** | {len(full_seeds)} | {dms('cRank', '+.1f')} | {dms('cka', '+.3f')} | "
                f"{dms('regMin', '+.4f')} | {dms('end_lin')} | {dms('end_knn')} | {dms('end_frz')} | {dms('bufH', '+.3f')} |"
            )

    # 3. Full 2x3 trajectory figure (bold mean +/- 1 SD ribbon + faint individual seed traces!)
    fig = Figure(figsize=(14.0, 7.6), layout="constrained")
    axes = fig.subplots(2, 3, sharex=True)
    blk_grid = np.arange(17, dtype=float)
    probe_grid = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16], dtype=float)
    dwell_blocks = [(b, b + 1) for b, (_, mode) in enumerate(core.BLOCK_SPEC) if mode == "dwell"]

    panels = [
        (axes[0, 0], "upd", blk_grid, "Cumulative Gradient Updates", None, True),
        (axes[0, 1], "cRank", blk_grid, "Label-Free: Centered RankMe", 104.6, False),
        (axes[0, 2], "cka", blk_grid, "Label-Free: CKA Drift (Lower = Better)", 0.0, False),
        (axes[1, 0], "lin", probe_grid, "A Posteriori: 5-Task Mean Linear (%)", 61.88, False),
        (axes[1, 1], "knn", probe_grid, "A Posteriori: 5-Task Mean kNN (%)", 53.18, False),
        (axes[1, 2], "frz", probe_grid, "A Posteriori: Step-0 Frozen-Head (%)", 61.88, False),
    ]

    for ax, key, xs, title, ref_y, is_step in panels:
        for i, (x0, x1) in enumerate(dwell_blocks):
            ax.axvspan(x0, x1, color="#e6e6e6", alpha=0.55, zorder=0, label="Dwell block" if i == 0 else None)
        if ref_y is not None:
            ax.axhline(ref_y, color="black", linestyle=":", linewidth=1.0, alpha=0.6)
        for arm, lbl, col, ls in ARM_ORDER:
            series_list = []
            for s in SEEDS:
                if arm not in raw[s]:
                    continue
                rows = raw[s][arm]["rows"]
                if key == "upd":
                    series_list.append([float(r["cum_updates"]) for r in rows])
                elif key == "cRank":
                    series_list.append([float(r["health"]["centered_rank"]) for r in rows])
                elif key == "cka":
                    series_list.append([float(r["health"]["cka_drift"]) for r in rows])
                else:
                    pm = {"lin": "mean_linear", "knn": "mean_knn", "frz": "mean_frozen_linear"}[key]
                    fresh = [rows[0]] + [r for r in rows[1:] if r.get("probes_fresh", False)]
                    fx = np.array([r["block"] for r in fresh], dtype=float)
                    fy = np.array([float(r["probes"][pm]) * 100.0 for r in fresh], dtype=float)
                    series_list.append(np.interp(probe_grid, fx, fy).tolist())
            if not series_list:
                continue
            arr = np.asarray(series_list, dtype=float)
            mean_y = arr.mean(axis=0)
            sd_y = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean_y)
            for s_i in range(arr.shape[0]):
                if is_step:
                    ax.step(xs, arr[s_i], where="post", color=col, alpha=0.18, linewidth=0.9)
                else:
                    ax.plot(xs, arr[s_i], color=col, alpha=0.20, linewidth=0.9)
            lw = 2.4 if arm == "closedloop_mpc_v3" else 1.7
            if is_step:
                if arr.shape[0] > 1:
                    ax.fill_between(xs, mean_y - sd_y, mean_y + sd_y, step="post", color=col, alpha=0.14)
                ax.step(xs, mean_y, where="post", color=col, linestyle=ls, linewidth=lw, label=lbl)
            else:
                if arr.shape[0] > 1:
                    ax.fill_between(xs, mean_y - sd_y, mean_y + sd_y, color=col, alpha=0.14)
                ax.plot(xs, mean_y, color=col, linestyle=ls, linewidth=lw, marker="o" if len(xs) < 12 else None, markersize=3.0, label=lbl)
        ax.set_title(title, fontsize=10.3)
        ax.set_xlim(0, 16)
        ax.grid(alpha=0.25)
        if ax in axes[1]:
            ax.set_xlabel("Completed Macro-Blocks (s16 Dwell-Skewed Stream)")

    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=7.6)
    fig.suptitle(f"FMPC-3 s16 Dwell-Skewed 5-Seed Trajectories ({len(full_seeds)}/5 Complete Seeds): Mean ± 1 SD + Seed Traces", fontsize=11.8)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    md_text = (
        f"# FMPC-3 s16 Dwell-Skewed Stream — 5-Seed Confirmation (Live Trajectories)\n\n"
        f"**{state}** · {stage} · Arms completed: **{n_done}/{n_tot}** · Updated `{updated}`\n\n"
        + "\n".join(agg_lines) + "\n"
        + "\n".join(delta_lines) + "\n"
    )
    nb = {
        "cells": [
            {"cell_type": "markdown", "id": "summary", "metadata": {}, "source": [line + "\n" for line in md_text.splitlines()]},
            {
                "cell_type": "code",
                "id": "trajectories",
                "execution_count": 1,
                "metadata": {},
                "source": ["from IPython.display import Image, display\n# Re-run run_fmpc3_s16_5seed.py to refresh\n"],
                "outputs": [{
                    "output_type": "display_data",
                    "data": {"image/png": png_b64, "text/plain": ["<FMPC-3 s16 5-Seed Trajectories>"]},
                    "metadata": {},
                }],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3 (.venv-gpu)", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    tmp = LIVE_NB.with_suffix(".tmp")
    tmp.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    os.replace(tmp, LIVE_NB)


def run_s16_arm(
    seed: int,
    arm_name: str,
    policy_mode: str,
    stream: dict[str, Any],
    zref_by_block: list[torch.Tensor],
    loader: core.ImageLoader,
    evaluator: core.FMPC1Evaluator,
    initial_plant: dict[str, Any],
    init_h: dict[str, Any],
    init_p: dict[str, Any],
    *,
    dedup_threshold: float,
    budget_cap: int = 192,
    fixed_schedule: list[tuple[int, float]] | None = None,
) -> dict[str, Any]:
    out_path = arm_receipt_path(seed, arm_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"[s16 Seed {seed}] Skipping completed arm: {arm_name}", flush=True)
        return core.read_json(out_path)

    n_blocks = len(stream["blocks"])
    print(f"\n[s16 Seed {seed}] Running arm: {arm_name} ({policy_mode}, tau={dedup_threshold:.4f})", flush=True)
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(initial_plant, model, opt, scaler)

    use_naive_reservoir = (policy_mode == "naive_uniform_replay")
    if use_naive_reservoir:
        buf_naive = core.StreamingFilterBuffer(capacity=core.BUFFER_CAPACITY, mode="uniform", seed=202604 + seed * 100)
        buf_dedup = None
    else:
        buf_naive = None
        buf_dedup = f2.DedupReservoirBuffer(capacity=core.BUFFER_CAPACITY, dedup_threshold=dedup_threshold, seed=202604 + seed * 100)

    mpc = (
        f3.DriftRateHealthMPC(init_h, PHASE2_DIR, budget_cap=budget_cap, total_blocks=n_blocks)
        if policy_mode == "mpc"
        else None
    )

    init_buf_diag = buf_naive.diagnostics() if buf_naive is not None else buf_dedup.diagnostics()  # type: ignore[union-attr]
    rows: list[dict[str, Any]] = [
        {
            "block": 0, "regime": -1, "mode": "init",
            "cum_updates": 0, "cum_train_s": 0.0, "cum_filter_s": 0.0, "cum_mpc_s": 0.0, "cum_monitor_s": 0.0,
            "health": init_h, "probes": init_p, "buffer": init_buf_diag,
        }
    ]

    cur_h = init_h
    cum_updates = 0
    cum_train_s = 0.0
    cum_filter_s = 0.0
    cum_mpc_s = 0.0
    cum_monitor_s = 0.0
    budget_rem = budget_cap
    online_forecasts: list[dict[str, Any]] = []
    t_arm0 = perf_counter()

    for blk_info in stream["blocks"]:
        k = int(blk_info["block"])
        z_ref = zref_by_block[k]

        t_dec0 = perf_counter()
        all_imgs = decode_s16_block(loader, blk_info, seed)
        t_decode = perf_counter() - t_dec0

        if use_naive_reservoir:
            assert buf_naive is not None
            action = {"updates": 12, "replay": 0.50, "filter": "uniform", "alpha": 0.5}
            sel_rng = np.random.default_rng(600_000 + seed * 1_000_000 + k * 1000)
            n_rep = 16
            n_cur = 16
            perm_idx = sel_rng.permutation(len(all_imgs))[: 12 * n_cur]
            t_tr0 = perf_counter()
            losses = []
            for s_i in range(12):
                cur_u8 = all_imgs[perm_idx[s_i * n_cur : (s_i + 1) * n_cur]]
                if len(buf_naive.images) >= 8:
                    rep_u8 = buf_naive.sample_replay(n_rep)
                    assert rep_u8 is not None
                    step_u8 = torch.cat([cur_u8, rep_u8], dim=0)
                else:
                    extra = sel_rng.choice(len(all_imgs), size=core.BATCH_SIZE - len(cur_u8), replace=False)
                    step_u8 = torch.cat([cur_u8, all_imgs[extra]], dim=0)
                batch_f = step_u8.to(core.DEVICE, non_blocking=True).float().div_(255.0)
                lv, _ = core.e202a.train(model, opt, scaler, batch_f, 500_000 + seed * 1_000_000 + k * 1000 + s_i, native=False)
                losses.append(lv)
            torch.cuda.synchronize()
            t_tr = perf_counter() - t_tr0
            t_f0 = perf_counter()
            ingest_stats = buf_naive.ingest_block(all_imgs, z_ref, int(blk_info["regime"]))
            t_flt = perf_counter() - t_f0
            telemetry = {"incoming_novelty": 0.0, "within_block_redundancy": 0.0, "info_density": 0.0}
            step_log = {
                "action": action, "updates": 12, "mean_loss": float(np.mean(losses)),
                "ingest": ingest_stats, "buffer": buf_naive.diagnostics(),
                "seconds_train": t_tr, "seconds_filter": t_flt,
            }
            mpc_info = None
        else:
            assert buf_dedup is not None
            scores, telemetry, t_flt = p5.score_from_cached_zref(z_ref, buf_dedup)
            mpc_info = None
            if policy_mode == "mpc":
                assert mpc is not None
                action, mpc_info = mpc.plan(k, cur_h, telemetry, budget_rem, buf_size=len(buf_dedup.images))
                cum_mpc_s += mpc_info["mpc_seconds"]
            elif policy_mode == "openloop":
                action = {"updates": 12, "replay": 0.50, "filter": "dedup_reservoir", "alpha": 0.5}
            elif policy_mode == "schedule":
                assert fixed_schedule is not None
                u_k, r_k = fixed_schedule[k]
                action = {"updates": int(u_k), "replay": float(r_k), "filter": "dedup_reservoir", "alpha": 0.5}
            else:
                raise ValueError(policy_mode)

            precomp = (all_imgs, z_ref, scores, telemetry, t_decode, t_flt)
            step_log = f3.execute_dedup_block_fast(
                model, opt, scaler, buf_dedup, blk_info, action,
                aug_seed_base=500_000 + seed * 1_000_000 + k * 1000,
                select_seed=600_000 + seed * 1_000_000 + k * 1000,
                precomputed=precomp,
            )
            del precomp

        del all_imgs
        cum_updates += step_log["updates"]
        budget_rem -= step_log["updates"]
        cum_train_s += step_log["seconds_train"]
        cum_filter_s += step_log["seconds_filter"]

        if step_log["updates"] > 0:
            t_m0 = perf_counter()
            h_now = evaluator.measure_health(model)
            cum_monitor_s += perf_counter() - t_m0
        else:
            h_now = cur_h

        fc_log = None
        if mpc is not None:
            fc_log = mpc.observe_transition(cur_h, telemetry, step_log["updates"], float(action["replay"]), h_now)
            online_forecasts.append({"block": k, "updates": step_log["updates"], "replay": action["replay"], **fc_log})

        do_probe = ((k + 1) % 2 == 0) or (k == n_blocks - 1)
        if do_probe:
            last_fresh = next((r for r in reversed(rows) if r.get("probes_fresh", r["block"] == 0)), rows[0])
            p_now = last_fresh["probes"] if cum_updates == last_fresh["cum_updates"] else evaluator.measure_probes(model)
        else:
            p_now = rows[-1]["probes"]
        cur_h = h_now

        rows.append({
            "block": k + 1, "regime": blk_info["regime"], "mode": blk_info["mode"],
            "action": step_log["action"], "updates": step_log["updates"], "cum_updates": cum_updates,
            "budget_rem": budget_rem, "cum_train_s": cum_train_s, "cum_filter_s": cum_filter_s,
            "cum_mpc_s": cum_mpc_s, "cum_monitor_s": cum_monitor_s, "mean_loss": step_log["mean_loss"],
            "telemetry": telemetry, "ingest": step_log["ingest"], "buffer": step_log["buffer"],
            "mpc_info": mpc_info, "forecast": fc_log, "health": h_now, "probes": p_now, "probes_fresh": do_probe,
        })

    del model, opt, scaler
    torch.cuda.empty_cache()

    summ = p12.summarize_phase1(rows)
    summ["total_mpc_s"] = cum_mpc_s
    summ["total_monitor_s"] = cum_monitor_s
    summ["total_wall_s"] = perf_counter() - t_arm0
    summ["tau_dedup"] = dedup_threshold
    payload = {
        "seed": seed, "arm": arm_name, "policy_mode": policy_mode,
        "summary": summ, "online_forecasts": online_forecasts, "rows": rows,
    }
    core.atomic_json(out_path, payload)
    e = rows[-1]
    print(
        f"  [s16 Seed {seed}] DONE {arm_name:<25} upd={e['cum_updates']:3d} | "
        f"cR={e['health']['centered_rank']:5.1f} nb={e['health']['neighbors']:.3f} cka={e['health']['cka_drift']:.3f} bufH={e['buffer']['regime_entropy']:.3f} | "
        f"lin={e['probes']['mean_linear']*100:5.2f}% knn={e['probes']['mean_knn']*100:5.2f}% frz={e['probes']['mean_frozen_linear']*100:5.2f}% ({summ['total_wall_s']/60:.1f} min)",
        flush=True,
    )
    publish_live_s16_notebook("Running", f"Finished Seed {seed}/5 · {arm_name} ({summ['total_wall_s']/60:.1f} min)")
    return payload


def run_seed(seed: int) -> None:
    if all(arm_receipt_path(seed, arm).exists() for arm, _, _, _ in ARM_ORDER):
        print(f"[s16 Seed {seed}] All 5 arms already complete on disk — skipping.", flush=True)
        return

    t_s0 = perf_counter()
    print(f"\n==================== STARTING s16 SEED {seed} (16-BLOCK DWELL STREAM) ====================", flush=True)
    publish_live_s16_notebook("Running", f"Seed {seed}/5 · Building dwell stream & caching frozen z_ref")

    stream = core.build_dwell_stream(seed=seed, smoke=False)
    with ThreadPoolExecutor(max_workers=8) as pool:
        loader = core.ImageLoader(pool, stream["image_names"])
        evaluator = core.FMPC1Evaluator(pool, stream, smoke=False)

        model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
        initial_plant = core.pack_plant(model, opt, scaler)
        init_h = evaluator.measure_health(model)
        init_p = evaluator.measure_probes(model)

        # Precompute frozen Step-0 centered z_ref ONCE across all 16 blocks (~48 MB RAM)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        b0_imgs = decode_s16_block(loader, stream["blocks"][0], seed)
        b0_raw = core.embed_uint8(model, b0_imgs, batch_size=32)
        ref_origin_mean = b0_raw[:128].mean(dim=0)
        b0_zref = core.center_normalize(b0_raw, ref_origin_mean)

        sim0 = b0_zref @ b0_zref.T
        sim0.fill_diagonal_(-1.0)
        p99 = float(np.percentile(sim0.amax(dim=1).numpy(), 99))
        tau_dedup = 0.5 * (p99 + 1.0)
        print(f"[s16 Seed {seed}] Calibrated tau_dedup = 0.5*(p99={p99:.4f} + 1.0) = {tau_dedup:.4f}", flush=True)

        zref_by_block: list[torch.Tensor] = [b0_zref]
        del b0_imgs, b0_raw, sim0
        for blk_info in stream["blocks"][1:]:
            imgs = decode_s16_block(loader, blk_info, seed)
            zref_by_block.append(core.center_normalize(core.embed_uint8(model, imgs, batch_size=32), ref_origin_mean))
            del imgs

        del model, opt, scaler
        torch.cuda.empty_cache()

        # 1. Closed-Loop Drift-Rate MPC (FMPC-3)
        mpc_res = run_s16_arm(
            seed, "closedloop_mpc_v3", "mpc", stream, zref_by_block, loader, evaluator,
            initial_plant, init_h, init_p, dedup_threshold=tau_dedup,
        )

        mpc_sched = [(int(r["action"]["updates"]), float(r["action"]["replay"])) for r in mpc_res["rows"][1:]]
        b_mpc = sum(a for a, _ in mpc_sched)
        unif_sched = f2.make_uniform_schedule(b_mpc, total_blocks=len(stream["blocks"]), replay=0.50)
        rng_shuf = np.random.default_rng(20261125 + seed * 97)
        shuf_sched = [mpc_sched[int(i)] for i in rng_shuf.permutation(len(mpc_sched))]
        core.atomic_json(
            seed_root(seed) / "fmpc3" / "matched-schedules.json",
            {"b_mpc": b_mpc, "mpc": mpc_sched, "uniform": unif_sched, "shuffled": shuf_sched},
        )
        print(f"[s16 Seed {seed}] Realized B_mpc3 = {b_mpc} / 192 (dwell_upd={sum(r['updates'] for r in mpc_res['rows'][1:] if r['mode']=='dwell')})", flush=True)

        # 2. Budget-Matched Uniform + DedupReservoirBuffer
        run_s16_arm(
            seed, "uniform_dedup_v3_matched", "schedule", stream, zref_by_block, loader, evaluator,
            initial_plant, init_h, init_p, dedup_threshold=tau_dedup, fixed_schedule=unif_sched,
        )

        # 3. Exact-Histogram Shuffled-Schedule Honesty Control
        run_s16_arm(
            seed, "shuffled_mpc_v3", "schedule", stream, zref_by_block, loader, evaluator,
            initial_plant, init_h, init_p, dedup_threshold=tau_dedup, fixed_schedule=shuf_sched,
        )

        # 4. Full-Cap Open-Loop Fixed 12/blk (B=192) + DedupReservoirBuffer
        run_s16_arm(
            seed, "openloop_dedup_res_192", "openloop", stream, zref_by_block, loader, evaluator,
            initial_plant, init_h, init_p, dedup_threshold=tau_dedup,
        )

        # 5. Full-Cap Naive Uniform Reservoir (B=192, no dedup filter)
        run_s16_arm(
            seed, "uniform_replay50", "naive_uniform_replay", stream, zref_by_block, loader, evaluator,
            initial_plant, init_h, init_p, dedup_threshold=tau_dedup,
        )

        del zref_by_block, loader, evaluator, initial_plant
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[s16 Seed {seed}] Complete in {(perf_counter() - t_s0)/60:.2f} min", flush=True)


def main() -> None:
    core.set_determinism()
    torch.set_num_threads(1)
    t0 = perf_counter()
    publish_live_s16_notebook("Running", "Starting 5-seed FMPC-3 s16 confirmation (reusing Seed 1)")

    for s in SEEDS:
        run_seed(s)

    total_min = (perf_counter() - t0) / 60.0
    publish_live_s16_notebook("Complete", f"All 5 s16 seeds (25 arms) complete in {total_min:.1f} min")
    print(f"\nALL 5 s16 SEEDS COMPLETE in {total_min:.2f} min ({datetime.now().isoformat(timespec='seconds')})", flush=True)


if __name__ == "__main__":
    main()
