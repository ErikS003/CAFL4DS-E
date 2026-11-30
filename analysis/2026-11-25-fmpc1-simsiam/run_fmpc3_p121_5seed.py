"""FMPC-3 5-Seed Confirmation on P1.2.1 Constructed Drive (Seeds 1–5).

Runs the 4-arm paired confirmation protocol across Seeds 1..5 of the 55-block P1.2.1 BDD100K walk
(55,615 arrivals across 18 weather x lighting eras, M=256 DedupReservoirBuffer, budget cap 660):
  1. closedloop_mpc_v3         : FMPC-3 DriftRateHealthMPC (rate-based cka_drift + geometry)
  2. uniform_dedup_v3_matched  : Open-loop fixed rate matching exact realized B_mpc updates
  3. shuffled_mpc_v3           : Exact-histogram permutation of MPC's (a_k, r_k) schedule
  4. openloop_dedup_res_660    : Full-cap open-loop fixed 12 upd/blk (B=660)

Seed 1 reuses the already-completed verified receipts under `results/p121-seed1/`.
Seeds 2–5 construct fresh independent P1.2.1 walks + causal Block-0 tau_dedup + disjoint 4x64 audit banks.

Optimizations (zero approximation, bit-for-bit identical embeddings & updates):
  - Frozen Step-0 `z_ref` embeddings are precomputed ONCE per seed (170 MB RAM, freed between seeds)
    instead of 4x per seed, saving ~36 min and freeing 350 MB VRAM before training starts.
  - A posteriori probes are measured every 5th block + endpoint (11 checkpoints/arm, zero effect on
    strictly label-free filtering/MPC).
  - Single-threaded BLAS/OpenMP + closed-form NumPy weighted Ridge + direct decoding (OpenMP-safe).
  - Disk footprint: < 5 MB per seed (~22 MB total across all 5 seeds; zero .pt checkpoints written).
  - Live progress notebook `results/p121-5seed/FMPC-3-P121-5Seed-Live.ipynb` updates atomically
    every 10 blocks and after every completed arm!
"""

from __future__ import annotations

import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gc
from hashlib import sha256
from io import BytesIO
import json
import math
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
from e203_support import image_stats
import run_fmpc1 as p12
import run_fmpc2 as f2
import run_fmpc3 as f3


SEEDS = (1, 2, 3, 4, 5)
PHASE2_DIR = core.OUT_ROOT / "seed1" / "phase2"
SUMMARY_DIR = core.OUT_ROOT / "p121-5seed"
LIVE_NB = SUMMARY_DIR / "FMPC-3-P121-5Seed-Live.ipynb"
STATUS_PATH = SUMMARY_DIR / "status.json"

ARM_ORDER = (
    ("closedloop_mpc_v3", "FMPC-3 Drift-Rate MPC", "#d62728"),
    ("uniform_dedup_v3_matched", "FMPC-3 Uniform Matched", "#0f766e"),
    ("shuffled_mpc_v3", "FMPC-3 Shuffled Control", "#b45309"),
    ("openloop_dedup_res_660", "Open-Loop Dedup (660)", "#64748b"),
)


def seed_root(seed: int) -> Path:
    return core.OUT_ROOT / f"p121-seed{seed}"


def arm_receipt_path(seed: int, arm: str) -> Path:
    root = seed_root(seed)
    # Seed 1's openloop_dedup_res_660 lives under fmpc2/ (exact same DedupReservoirBuffer & stream)
    if seed == 1 and arm == "openloop_dedup_res_660":
        p_f2 = root / "fmpc2" / f"{arm}.json"
        if p_f2.exists():
            return p_f2
    return root / "fmpc3" / f"{arm}.json"


def build_p121_stream_for_seed(pool: ThreadPoolExecutor, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct or load the deterministic P1.2.1 walk + disjoint 4x64 visual audit banks for `seed`."""
    root = seed_root(seed)
    root.mkdir(parents=True, exist_ok=True)
    design_path = root / "design.json"
    stream_path = root / "stream.json"
    if design_path.exists() and stream_path.exists():
        return core.read_json(design_path), core.read_json(stream_path)

    index = core.e202a.TrainIndex(pool)
    walk = core.e202a.RegimeStream(
        index, batch_size=core.BATCH_SIZE, seed=seed, canary_seed=0, order="walk",
        support_per_canary=100, query_per_canary=100, stratify_canary=True,
        select_support_per_canary=150, select_query_per_canary=150, well_fraction=0.05,
    )
    arrivals = [(batch.era, [int(i) for i in batch.images]) for batch in walk]
    ordered_ids = [i for _, batch in arrivals for i in batch]
    used = set(ordered_ids)
    if len(used) != len(ordered_ids) or len(walk.era_names) != 18:
        raise ValueError(f"Seed {seed}: expected single pass through 18 eras with unique frame IDs")

    blocks = []
    count = math.ceil(len(arrivals) / core.BATCHES_PER_BLOCK)
    for k, positions in enumerate(np.array_split(np.arange(len(arrivals)), count)):
        entries = [arrivals[int(i)] for i in positions]
        eras = Counter(era for era, images in entries for _ in images)
        batches = [images for _, images in entries]
        blocks.append({
            "block": k,
            "regime": eras.most_common(1)[0][0],
            "mode": "walk",
            "batches": batches,
            "jittered": [False] * len(batches),
            "unique_images": sum(eras.values()),
            "era_frames": dict(eras),
        })

    # Disjoint 4x64 pixel-PCA visual audit banks strictly from held-out frames (label-free)
    rng = np.random.default_rng(203001 + seed * 100)
    candidates = rng.permutation(sorted(set(range(len(index.paths))) - used))[:1536]
    projection = core.read_json(core.E203_STREAM_PATH)
    pixels = np.array(list(pool.map(image_stats, (index.paths[int(i)] for i in candidates))))
    scores = ((pixels - projection["statistics_mean"]) / np.maximum(projection["statistics_sd"], 1e-6)) @ projection["pca_axis"]
    banks: dict[str, list[int]] = {}
    prefixes: set[str] = set()
    for group, places in enumerate(np.array_split(np.argsort(scores, kind="stable"), 4)):
        selected = []
        for i in rng.permutation(candidates[places]):
            prefix = index.paths[int(i)].stem.split("-")[0]
            if prefix in prefixes:
                continue
            prefixes.add(prefix)
            selected.append(int(i))
            if len(selected) == 64:
                break
        if len(selected) != 64:
            raise ValueError(f"Seed {seed}: insufficient held-out images for audit group {group}")
        banks[str(group)] = selected
    assert not used.intersection(i for bank in banks.values() for i in bank)

    names = {str(i): path.name for i, path in enumerate(index.paths)}
    fingerprint = sha256("\n".join(names[str(i)] for i in ordered_ids).encode()).hexdigest()
    design = {
        "seed": seed,
        "frames": len(ordered_ids),
        "minibatches": len(arrivals),
        "blocks": len(blocks),
        "budget_cap": 12 * len(blocks),
        "era_names": {str(k): v for k, v in walk.era_names.items()},
        "order_sha256": fingerprint,
        "audit_banks": banks,
    }
    stream = {"blocks": blocks, "regime_banks": banks, "image_names": names}
    core.atomic_json(design_path, design)
    core.atomic_json(stream_path, stream)
    return design, stream


def score_from_cached_zref(
    z_ref: torch.Tensor,
    buf: f2.DedupReservoirBuffer,
) -> tuple[np.ndarray, dict[str, float], float]:
    """Compute exact FMPC-3 frame scores and label-free telemetry from cached frozen z_ref."""
    t0 = perf_counter()
    sim_ref_self = z_ref @ z_ref.T
    sim_ref_self.fill_diagonal_(-1.0)
    max_within = sim_ref_self.amax(dim=1)
    red_ref = float(max_within.mean())
    within_dist = 1.0 - max_within.numpy()
    non_dup_frac = float((max_within <= buf.dedup_threshold).float().mean())

    buf_mat = buf._ref_mat()
    if buf_mat is None or len(buf_mat) == 0:
        nov_dist = within_dist.copy()
        frac_dedup = 0.0
    else:
        max_sim = (z_ref @ buf_mat.T).amax(dim=1).numpy()
        nov_dist = 1.0 - max_sim
        frac_dedup = float((max_sim > buf.dedup_threshold).mean())

    score = 0.5 * core.midranks(nov_dist) + 0.5 * core.midranks(within_dist)
    telemetry = {
        "incoming_novelty": float(nov_dist.mean()),
        "within_block_redundancy": red_ref,
        "non_dup_frac": non_dup_frac,
        "frac_above_dedup": frac_dedup,
        "info_density": float(nov_dist.mean() * non_dup_frac),
    }
    return score, telemetry, perf_counter() - t0


def collect_5seed_summary() -> dict[int, dict[str, dict[str, Any]]]:
    """Load all completed endpoint summaries across Seeds 1..5."""
    out: dict[int, dict[str, dict[str, Any]]] = {}
    for s in SEEDS:
        out[s] = {}
        for arm, _, _ in ARM_ORDER:
            p = arm_receipt_path(s, arm)
            if p.exists():
                d = core.read_json(p)
                rows = d["rows"]
                fr = [r for r in rows[1:] if r.get("probes_fresh", True)]
                e = rows[-1]
                p0 = rows[0]["probes"]
                h, pr, b = e["health"], e["probes"], e["buffer"]
                out[s][arm] = {
                    "updates": int(e["cum_updates"]),
                    "cRank": float(h["centered_rank"]),
                    "nbr": float(h["neighbors"]),
                    "cka": float(h["cka_drift"]),
                    "regMin": float(h["regime_margin_min"]),
                    "bufH": float(b["regime_entropy"]),
                    "end_lin": float(pr["mean_linear"]) * 100.0,
                    "d_lin": (float(pr["mean_linear"]) - float(p0["mean_linear"])) * 100.0,
                    "mean_lin": float(np.mean([r["probes"]["mean_linear"] for r in fr])) * 100.0,
                    "end_knn": float(pr["mean_knn"]) * 100.0,
                    "d_knn": (float(pr["mean_knn"]) - float(p0["mean_knn"])) * 100.0,
                    "mean_knn": float(np.mean([r["probes"]["mean_knn"] for r in fr])) * 100.0,
                    "end_frz": float(pr["mean_frozen_linear"]) * 100.0,
                    "weath_knn": (float(pr["weather kNN"]) - float(p0["weather kNN"])) * 100.0,
                    "train_s": float(e["cum_train_s"]),
                    "mpc_s": float(e.get("cum_mpc_s", 0.0)),
                }
    return out


def publish_live_5seed_notebook(state: str, stage: str, live_progress: dict[str, Any] | None = None) -> None:
    """Atomically publish the 5-seed progress notebook with live paired statistics & chart."""
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    updated = datetime.now().astimezone().isoformat(timespec="seconds").replace("T", " ")
    data = collect_5seed_summary()

    # Count completed arms
    n_done = sum(len(v) for v in data.values())
    n_tot = len(SEEDS) * len(ARM_ORDER)
    status_blob = {
        "state": state,
        "stage": stage,
        "updated": updated,
        "arms_completed": f"{n_done}/{n_tot}",
        "per_seed_completed": {str(s): list(data[s].keys()) for s in SEEDS},
        "live_progress": live_progress or {},
    }
    core.atomic_json(STATUS_PATH, status_blob)

    # Aggregate paired mean +/- SD over seeds that have completed ALL 4 arms (and over any completed seeds per arm)
    full_seeds = [s for s in SEEDS if len(data[s]) == len(ARM_ORDER)]
    agg_lines = [
        f"### Paired 5-Seed Aggregate (Complete Seeds: `{full_seeds}` — {len(full_seeds)}/5)",
        "",
        "| Arm | n | Upd | End cRank | End CKA | End regMin | End Lin (%) | Mean Lin (%) | End kNN (%) | Weather ΔkNN (pp) | End Frz (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, label, _ in ARM_ORDER:
        vals = [data[s][arm] for s in SEEDS if arm in data[s]]
        if not vals:
            agg_lines.append(f"| {label} | 0 | – | – | – | – | – | – | – | – | – |")
            continue
        def ms(k: str, fmt: str = ".2f") -> str:
            arr = np.array([v[k] for v in vals], dtype=float)
            if len(arr) == 1:
                return f"{arr[0]:{fmt}}"
            return f"{arr.mean():{fmt}} ± {arr.std(ddof=1):{fmt}}"
        agg_lines.append(
            f"| **{label}** | {len(vals)} | {ms('updates', '.0f')} | {ms('cRank', '.1f')} | "
            f"{ms('cka', '.3f')} | {ms('regMin', '.4f')} | {ms('end_lin')} | {ms('mean_lin')} | "
            f"{ms('end_knn')} | {ms('weath_knn', '+.2f')} | {ms('end_frz')} |"
        )

    # Paired deltas (MPC vs Shuffled & MPC vs Uniform Matched)
    delta_lines = ["", "### Paired Differences Across Completed Seeds (MPC minus Control)", ""]
    if full_seeds:
        delta_lines.append("| Comparison | n | Δ cRank | Δ CKA (neg=less drift) | Δ End Lin (pp) | Δ Mean Lin (pp) | Δ End kNN (pp) | Δ Weather kNN (pp) | Δ Frz (pp) |")
        delta_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ctrl_arm, ctrl_lbl in [("shuffled_mpc_v3", "MPC − Shuffled"), ("uniform_dedup_v3_matched", "MPC − Uniform Matched"), ("openloop_dedup_res_660", "MPC − OpenLoop 660")]:
            def dms(k: str, fmt: str = "+.2f") -> str:
                arr = np.array([data[s]["closedloop_mpc_v3"][k] - data[s][ctrl_arm][k] for s in full_seeds], dtype=float)
                if len(arr) == 1:
                    return f"{arr[0]:{fmt}}"
                return f"{arr.mean():{fmt}} ± {arr.std(ddof=1):.2f}"
            delta_lines.append(
                f"| **{ctrl_lbl}** | {len(full_seeds)} | {dms('cRank', '+.1f')} | {dms('cka', '+.3f')} | "
                f"{dms('end_lin')} | {dms('mean_lin')} | {dms('end_knn')} | {dms('weath_knn')} | {dms('end_frz')} |"
            )
    else:
        delta_lines.append("_Waiting for first full seed..._")

    # Per-seed breakdown table
    seed_lines = [
        "",
        "### Per-Seed Receipts",
        "",
        "| Seed | Arm | Upd | cRank | CKA | End Lin (%) | End kNN (%) | Weath ΔkNN | End Frz (%) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in SEEDS:
        for arm, label, _ in ARM_ORDER:
            if arm in data[s]:
                v = data[s][arm]
                seed_lines.append(
                    f"| {s} | {label} | {v['updates']} | {v['cRank']:.1f} | {v['cka']:.3f} | "
                    f"{v['end_lin']:.2f} | {v['end_knn']:.2f} | {v['weath_knn']:+.2f} | {v['end_frz']:.2f} |"
                )

    # Render clean 2x3 summary figure across completed seeds
    fig = Figure(figsize=(13.0, 6.8), layout="constrained")
    axes = fig.subplots(2, 3)
    plot_specs = [
        ("cRank", "Label-Free: Endpoint Centered RankMe", False),
        ("cka", "Label-Free: Endpoint CKA Drift (Lower = Better)", False),
        ("end_lin", "A Posteriori: Endpoint Refit Linear (%)", False),
        ("end_knn", "A Posteriori: Endpoint Mean kNN (%)", False),
        ("weath_knn", "A Posteriori: Weather ΔkNN vs Step-0 (pp)", True),
        ("end_frz", "A Posteriori: Frozen-Head Linear (%)", False),
    ]
    x_pos = np.arange(len(ARM_ORDER))
    short_lbl = ["F3 MPC", "Unif Match", "Shuffled", "Open 660"]
    for ax, (metric, title, zero_line) in zip(axes.flat, plot_specs):
        for i, (arm, _, col) in enumerate(ARM_ORDER):
            vals = [data[s][arm][metric] for s in SEEDS if arm in data[s]]
            if not vals:
                continue
            mean_v = float(np.mean(vals))
            sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ax.bar(i, mean_v, width=0.55, color=col, alpha=0.80, edgecolor="black", linewidth=0.6)
            if len(vals) > 1:
                ax.errorbar(i, mean_v, yerr=sd_v, fmt="none", ecolor="black", capsize=4, linewidth=1.2)
            # Individual seed dots (paired visibility!)
            jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else [0.0]
            ax.scatter([i + j for j in jitter], vals, color="white", edgecolor="black", s=28, zorder=5)
        if zero_line:
            ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(short_lbl, fontsize=8.4)
        ax.set_title(title, fontsize=10.2)
        ax.grid(axis="y", alpha=0.25)

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=115)
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    prog_str = ""
    if live_progress:
        prog_str = f"\n\n**Current arm progress:** `{live_progress}`"

    md_text = (
        f"# FMPC-3 P1.2.1 — 5-Seed Confirmation (Live Dashboard)\n\n"
        f"**{state}** · {stage} · Arms completed: **{n_done}/{n_tot}** · Updated `{updated}`{prog_str}\n\n"
        + "\n".join(agg_lines) + "\n"
        + "\n".join(delta_lines) + "\n"
        + "\n".join(seed_lines) + "\n"
    )

    live_code = """from time import sleep
import json, sys
from pathlib import Path
from IPython.display import Image, Markdown, display

sys.path.insert(0, r"c:/CAFL-E/analysis/2026-11-25-fmpc1-simsiam")
import run_fmpc3_p121_5seed as runner

NB_PATH = runner.LIVE_NB
REFRESH_SECONDS = 20

view_md = display(Markdown("Loading 5-seed live snapshot..."), display_id=True)
view_img = display(Markdown(""), display_id=True)
last_ts = None

try:
    while True:
        st = json.loads(runner.STATUS_PATH.read_text(encoding="utf-8"))
        if st["updated"] != last_ts:
            last_ts = st["updated"]
            nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
            view_md.update(Markdown("".join(nb["cells"][0]["source"])))
            b64 = nb["cells"][1]["outputs"][0]["data"]["image/png"]
            import base64
            view_img.update(Image(data=base64.b64decode(b64)))
        if st["state"] == "Complete":
            break
        sleep(REFRESH_SECONDS)
except KeyboardInterrupt:
    pass
"""

    nb = {
        "cells": [
            {"cell_type": "markdown", "id": "summary", "metadata": {}, "source": [line + "\n" for line in md_text.splitlines()]},
            {
                "cell_type": "code",
                "id": "live_viewer",
                "execution_count": 1,
                "metadata": {},
                "source": [line + "\n" for line in live_code.splitlines()],
                "outputs": [
                    {
                        "output_type": "display_data",
                        "data": {"image/png": png_b64, "text/plain": ["<FMPC-3 5-Seed P1.2.1 Dashboard>"]},
                        "metadata": {},
                    }
                ],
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


def run_cached_arm(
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
    budget_cap: int,
    fixed_schedule: list[tuple[int, float]] | None = None,
) -> dict[str, Any]:
    out_path = arm_receipt_path(seed, arm_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"[Seed {seed}] Skipping completed arm: {arm_name}", flush=True)
        return core.read_json(out_path)

    n_blocks = len(stream["blocks"])
    print(f"\n[Seed {seed}] Running arm: {arm_name} ({policy_mode}, blocks={n_blocks}, cap={budget_cap}, tau={dedup_threshold:.4f})", flush=True)
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(initial_plant, model, opt, scaler)
    buf = f2.DedupReservoirBuffer(capacity=core.BUFFER_CAPACITY, dedup_threshold=dedup_threshold, seed=202604 + seed * 100)

    mpc = (
        f3.DriftRateHealthMPC(init_h, PHASE2_DIR, budget_cap=budget_cap, total_blocks=n_blocks)
        if policy_mode == "mpc"
        else None
    )

    rows: list[dict[str, Any]] = [
        {
            "block": 0,
            "regime": -1,
            "mode": "init",
            "cum_updates": 0,
            "cum_train_s": 0.0,
            "cum_filter_s": 0.0,
            "cum_mpc_s": 0.0,
            "cum_monitor_s": 0.0,
            "health": init_h,
            "probes": init_p,
            "buffer": buf.diagnostics(),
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
        flat_ids = [idx for ids in blk_info["batches"] for idx in ids]
        all_imgs = loader.decode_uint8(flat_ids, jitter=False, seed=0)
        t_decode = perf_counter() - t_dec0

        scores, telemetry, t_filter = score_from_cached_zref(z_ref, buf)

        mpc_info = None
        if policy_mode == "mpc":
            assert mpc is not None
            action, mpc_info = mpc.plan(k, cur_h, telemetry, budget_rem, buf_size=len(buf.images))
            cum_mpc_s += mpc_info["mpc_seconds"]
        elif policy_mode == "openloop":
            action = {"updates": 12, "replay": 0.50, "filter": "dedup_reservoir", "alpha": 0.5}
        elif policy_mode == "schedule":
            assert fixed_schedule is not None
            u_k, r_k = fixed_schedule[k]
            action = {"updates": int(u_k), "replay": float(r_k), "filter": "dedup_reservoir", "alpha": 0.5}
        else:
            raise ValueError(policy_mode)

        precomp = (all_imgs, z_ref, scores, telemetry, t_decode, t_filter)
        step_log = f3.execute_dedup_block_fast(
            model,
            opt,
            scaler,
            buf,
            blk_info,
            action,
            aug_seed_base=500_000 + seed * 1_000_000 + k * 1000,
            select_seed=600_000 + seed * 1_000_000 + k * 1000,
            precomputed=precomp,
        )
        del precomp, all_imgs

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

        # Measure a posteriori probes every 5th block + endpoint (11 checkpoints/arm, zero effect on control)
        do_probe = ((k + 1) % 5 == 0) or (k == n_blocks - 1)
        if do_probe:
            last_fresh = next((r for r in reversed(rows) if r.get("probes_fresh", r["block"] == 0)), rows[0])
            p_now = last_fresh["probes"] if cum_updates == last_fresh["cum_updates"] else evaluator.measure_probes(model)
        else:
            p_now = rows[-1]["probes"]
        cur_h = h_now

        rows.append({
            "block": k + 1,
            "regime": blk_info["regime"],
            "mode": blk_info["mode"],
            "action": step_log["action"],
            "updates": step_log["updates"],
            "cum_updates": cum_updates,
            "budget_rem": budget_rem,
            "cum_train_s": cum_train_s,
            "cum_filter_s": cum_filter_s,
            "cum_mpc_s": cum_mpc_s,
            "cum_monitor_s": cum_monitor_s,
            "mean_loss": step_log["mean_loss"],
            "telemetry": telemetry,
            "ingest": step_log["ingest"],
            "buffer": step_log["buffer"],
            "mpc_info": mpc_info,
            "forecast": fc_log,
            "health": h_now,
            "probes": p_now,
            "probes_fresh": do_probe,
        })

        if ((k + 1) % 5 == 0) or (k == n_blocks - 1):
            print(
                f"  [s{seed}] blk {k:02d} (R{blk_info['regime']:>2}) a={step_log['updates']:2d} (cum={cum_updates:3d}) | "
                f"cR={h_now['centered_rank']:5.1f} nb={h_now['neighbors']:.3f} cka={h_now['cka_drift']:.3f} rM={h_now['regime_margin_min']:.4f} | "
                f"lin={p_now['mean_linear']*100:5.2f} knn={p_now['mean_knn']*100:5.2f} frz={p_now['mean_frozen_linear']*100:5.2f}",
                flush=True,
            )
        if ((k + 1) % 10 == 0) and (k != n_blocks - 1):
            publish_live_5seed_notebook(
                "Running",
                f"Seed {seed}/5 · {arm_name} ({k+1}/{n_blocks} blocks)",
                {"seed": seed, "arm": arm_name, "block": f"{k+1}/{n_blocks}", "cum_updates": cum_updates},
            )

    del model, opt, scaler
    torch.cuda.empty_cache()

    summ = p12.summarize_phase1(rows)
    summ["total_mpc_s"] = cum_mpc_s
    summ["total_monitor_s"] = cum_monitor_s
    summ["total_wall_s"] = perf_counter() - t_arm0
    summ["tau_dedup"] = dedup_threshold
    payload = {
        "seed": seed,
        "arm": arm_name,
        "policy_mode": policy_mode,
        "summary": summ,
        "online_forecasts": online_forecasts,
        "rows": rows,
    }
    core.atomic_json(out_path, payload)
    publish_live_5seed_notebook("Running", f"Finished Seed {seed}/5 · {arm_name} ({summ['total_wall_s']/60:.1f} min)")
    return payload


def run_seed(seed: int) -> None:
    # Fast skip if all 4 arms for this seed already exist on disk!
    if all(arm_receipt_path(seed, arm).exists() for arm, _, _ in ARM_ORDER):
        print(f"[Seed {seed}] All 4 arms already complete on disk — skipping.", flush=True)
        return

    t_s0 = perf_counter()
    print(f"\n==================== STARTING SEED {seed} (P1.2.1 55-BLOCK WALK) ====================", flush=True)
    publish_live_5seed_notebook("Running", f"Seed {seed}/5 · Preparing stream & caching frozen Step-0 z_ref")

    with ThreadPoolExecutor(max_workers=8) as pool:
        design, stream = build_p121_stream_for_seed(pool, seed)
        loader = core.ImageLoader(pool, stream["image_names"])
        evaluator = core.FMPC1Evaluator(pool, stream, smoke=False)

        model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
        initial_plant = core.pack_plant(model, opt, scaler)
        init_h = evaluator.measure_health(model)
        init_p = evaluator.measure_probes(model)

        # Precompute frozen Step-0 centered z_ref ONCE across all 55 blocks (~2.5 min, 170 MB RAM)!
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        b0_ids = [idx for batch in stream["blocks"][0]["batches"] for idx in batch]
        b0_imgs = loader.decode_uint8(b0_ids, jitter=False, seed=0)
        b0_raw = core.embed_uint8(model, b0_imgs, batch_size=32)
        ref_origin_mean = b0_raw[:128].mean(dim=0)
        b0_zref = core.center_normalize(b0_raw, ref_origin_mean)

        # Causal Block-0 near-duplicate threshold calibration: midpoint between p99 and 1.0
        sim0 = b0_zref @ b0_zref.T
        sim0.fill_diagonal_(-1.0)
        p99 = float(np.percentile(sim0.amax(dim=1).numpy(), 99))
        tau_dedup = 0.5 * (p99 + 1.0)
        design["block0_nn_p99"] = p99
        design["tau_dedup"] = tau_dedup
        core.atomic_json(seed_root(seed) / "design.json", design)
        print(f"[Seed {seed}] Calibrated tau_dedup = 0.5*(p99={p99:.4f} + 1.0) = {tau_dedup:.4f}", flush=True)

        t_emb0 = perf_counter()
        zref_by_block: list[torch.Tensor] = [b0_zref]
        del b0_imgs, b0_raw, sim0
        for blk_info in stream["blocks"][1:]:
            flat_ids = [idx for ids in blk_info["batches"] for idx in ids]
            imgs = loader.decode_uint8(flat_ids, jitter=False, seed=0)
            zref_by_block.append(core.center_normalize(core.embed_uint8(model, imgs, batch_size=32), ref_origin_mean))
            del imgs
        print(f"[Seed {seed}] Cached frozen z_ref for all {len(zref_by_block)} blocks in {perf_counter()-t_emb0:.1f}s", flush=True)

        # Free Step-0 reference encoder completely from GPU before running any of the 4 training arms!
        del model, opt, scaler
        torch.cuda.empty_cache()

        budget_cap = int(design["budget_cap"])
        n_blocks = len(stream["blocks"])

        # 1. Closed-Loop Drift-Rate MPC (FMPC-3)
        mpc_res = run_cached_arm(
            seed, "closedloop_mpc_v3", "mpc", stream, zref_by_block, loader, evaluator,
            initial_plant, init_h, init_p, dedup_threshold=tau_dedup, budget_cap=budget_cap,
        )

        mpc_sched = [(int(r["action"]["updates"]), float(r["action"]["replay"])) for r in mpc_res["rows"][1:]]
        b_mpc = sum(a for a, _ in mpc_sched)
        unif_sched = f2.make_uniform_schedule(b_mpc, total_blocks=n_blocks, replay=0.50)
        rng_shuf = np.random.default_rng(20261125 + seed * 97)
        shuf_sched = [mpc_sched[int(i)] for i in rng_shuf.permutation(len(mpc_sched))]
        core.atomic_json(
            seed_root(seed) / "fmpc3" / "matched-schedules.json",
            {"b_mpc": b_mpc, "mpc": mpc_sched, "uniform": unif_sched, "shuffled": shuf_sched},
        )
        print(f"[Seed {seed}] Realized B_mpc3 = {b_mpc} / {budget_cap}", flush=True)

        # 2. Budget-Matched Uniform Open-Loop + DedupReservoirBuffer
        run_cached_arm(
            seed, "uniform_dedup_v3_matched", "schedule", stream, zref_by_block, loader, evaluator,
            initial_plant, init_h, init_p, dedup_threshold=tau_dedup, budget_cap=budget_cap,
            fixed_schedule=unif_sched,
        )

        # 3. Exact-Histogram Shuffled-Schedule Honesty Control
        run_cached_arm(
            seed, "shuffled_mpc_v3", "schedule", stream, zref_by_block, loader, evaluator,
            initial_plant, init_h, init_p, dedup_threshold=tau_dedup, budget_cap=budget_cap,
            fixed_schedule=shuf_sched,
        )

        # 4. Full-Cap Open-Loop Fixed 12 upd/blk (B=660) + DedupReservoirBuffer
        run_cached_arm(
            seed, "openloop_dedup_res_660", "openloop", stream, zref_by_block, loader, evaluator,
            initial_plant, init_h, init_p, dedup_threshold=tau_dedup, budget_cap=budget_cap,
        )

        del zref_by_block, loader, evaluator, initial_plant
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[Seed {seed}] Complete in {(perf_counter() - t_s0)/60:.2f} min", flush=True)


def main() -> None:
    core.set_determinism()
    torch.set_num_threads(1)
    t0 = perf_counter()
    publish_live_5seed_notebook("Running", "Starting 5-seed FMPC-3 P1.2.1 confirmation (reusing Seed 1)")

    for s in SEEDS:
        run_seed(s)

    total_min = (perf_counter() - t0) / 60.0
    publish_live_5seed_notebook("Complete", f"All 5 seeds (20 arms) complete in {total_min:.1f} min")
    print(f"\nALL 5 SEEDS COMPLETE in {total_min:.2f} min ({datetime.now().isoformat(timespec='seconds')})", flush=True)


if __name__ == "__main__":
    main()
