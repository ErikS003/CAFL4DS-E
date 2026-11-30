"""3-Seed Randomly-Spread Streaming Schedule Baselines (Keeping Real Chronological Stream Order Intact).

For each (stream, seed), matches the exact realized `Ours (sat=1, c=0.75, M=128)` budget:
  - `rand_upd_rep0`  : U = U_R5  minibatches sampled uniformly without replacement across real stream (0% replay)
  - `rand_comp_rep0` : U = U_comp minibatches (U_R5 + exact overhead eq.) across real stream (0% replay)
  - `rand_upd_rep50` : U = U_R5  minibatches across real stream + 50% uniform reservoir replay (B_buf=256)
  - `rand_comp_rep50`: U = U_comp minibatches across real stream + 50% uniform reservoir replay (B_buf=256)

Balanced zero-overlap dual-GPU split (~1.7h wall-clock):
  --role rtx2080 : P121 Seeds 1-2 (8 runs) + s16 Seed 1 (4 runs)
  --role t4      : P121 Seed 3 (4 runs)    + s16 Seeds 2-3 (8 runs)

All runs save atomically with skip-if-exists under `results/t4_final_5seed/main_3seed_c0p75/` (zero .pt saved).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gc
import os
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch

import fmpc1_core as core
import run_fmpc1 as p12
import run_fmpc3_s16_5seed as s16
import run_h1_3metric_5seed as h1
import run_main_3seed_c0p75_baselines as mb
import run_t4_final_consolidation_5seed as fin


def sample_random_block_counts(stream: dict[str, Any], target_updates: int, rng_seed: int) -> list[int]:
    """Uniformly sample `target_updates` minibatch slots without replacement across all arriving minibatches
    in the real chronological stream, returning per-block step counts summing exactly to `target_updates`."""
    blk_caps = [len(b["batches"]) for b in stream["blocks"]]
    total_slots = sum(blk_caps)
    assert 0 <= target_updates <= total_slots, f"{target_updates} > {total_slots}"
    # Map each flat slot -> block index
    slot_to_blk = np.concatenate([np.full(cap, bi, dtype=np.int32) for bi, cap in enumerate(blk_caps)])
    rng = np.random.default_rng(rng_seed)
    chosen = rng.choice(total_slots, size=target_updates, replace=False)
    counts = np.bincount(slot_to_blk[chosen], minlength=len(blk_caps))
    out = [int(c) for c in counts]
    assert sum(out) == target_updates
    return out


def run_rand_spread_arm(
    *,
    out_path: Path,
    arm_name: str,
    stream_tag: str,
    seed: int,
    target_updates: int,
    use_replay50: bool,
    meta_extra: dict[str, Any],
    stream: dict[str, Any],
    loader: core.ImageLoader,
    evaluator: core.FMPC1Evaluator,
    initial_plant: dict[str, Any],
    init_h: dict[str, Any],
    init_p: dict[str, Any],
    init_ft: dict[str, float],
    probe_every: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"[{stream_tag} s{seed}] Skipping completed: {arm_name}", flush=True)
        return

    t0 = perf_counter()
    n_blocks = len(stream["blocks"])
    rep_tag = "50% UnifRep" if use_replay50 else "0% Replay"
    print(f"\n[{stream_tag} s{seed}] Running {arm_name} (Rand-Spread Real Stream, U={target_updates}, {rep_tag})", flush=True)

    # Same deterministic schedule per (stream, seed, target_updates) so rep0 & rep50 share exact block counts
    sched_seed = 920_000 + seed * 1009 + (17 if stream_tag == "s16" else 53) + (1 if "comp" in arm_name else 0)
    steps_per_blk = sample_random_block_counts(stream, target_updates, sched_seed)

    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(initial_plant, model, opt, scaler)

    if stream_tag == "P121" and seed == 1:
        buf_seed, seed_mult = 202604, 0
    else:
        buf_seed, seed_mult = 202604 + seed * 100, seed * 1_000_000

    buf_naive = core.StreamingFilterBuffer(capacity=core.BUFFER_CAPACITY, mode="uniform", seed=buf_seed)
    rows: list[dict[str, Any]] = [
        {
            "block": 0, "regime": -1, "mode": "init",
            "cum_updates": 0, "cum_train_s": 0.0, "cum_filter_s": 0.0, "cum_mpc_s": 0.0, "cum_monitor_s": 0.0,
            "health": init_h, "probes": init_p, "buffer": buf_naive.diagnostics(),
        }
    ]
    cur_h = init_h
    cum_updates = 0
    cum_train_s = cum_filter_s = cum_monitor_s = 0.0

    for blk_info in stream["blocks"]:
        k = int(blk_info["block"])
        if stream_tag == "s16":
            all_imgs = s16.decode_s16_block(loader, blk_info, seed)
        else:
            flat_ids = [idx for ids in blk_info["batches"] for idx in ids]
            all_imgs = loader.decode_uint8(flat_ids, jitter=False, seed=0)

        u_req = steps_per_blk[k]
        r_req = (0.0 if k == 0 else 0.50) if use_replay50 else 0.0

        step_log = fin.execute_subsampled_block(
            model, opt, scaler, None, buf_naive, len(blk_info["batches"]),
            all_imgs, None, None, None, int(blk_info["regime"]),
            n_steps=u_req, replay_ratio=r_req,
            aug_seed_base=500_000 + seed_mult + k * 1000,
            select_seed=600_000 + seed_mult + k * 1000,
            use_priority=False,
        )
        del all_imgs
        if (k + 1) % 10 == 0:
            gc.collect()

        cum_updates += step_log["updates"]
        cum_train_s += step_log["seconds_train"]
        cum_filter_s += step_log["seconds_ingest"]

        do_probe = ((k + 1) % probe_every == 0) or (k == n_blocks - 1)
        if (do_probe or (k == n_blocks - 1)) and step_log["updates"] > 0:
            t_m0 = perf_counter()
            h_now = evaluator.measure_health(model)
            cum_monitor_s += perf_counter() - t_m0
        else:
            h_now = cur_h

        if do_probe:
            last_fresh = next((r for r in reversed(rows) if r.get("probes_fresh", r["block"] == 0)), rows[0])
            p_now = last_fresh["probes"] if cum_updates == last_fresh["cum_updates"] else evaluator.measure_probes(model)
        else:
            p_now = rows[-1]["probes"]
        cur_h = h_now

        rows.append({
            "block": k + 1, "regime": blk_info["regime"], "mode": blk_info["mode"],
            "action": {"updates": step_log["updates"], "replay": r_req}, "updates": step_log["updates"],
            "cum_updates": cum_updates,
            "cum_train_s": cum_train_s, "cum_filter_s": cum_filter_s, "cum_mpc_s": 0.0, "cum_monitor_s": cum_monitor_s,
            "mean_loss": step_log["mean_loss"], "buffer": step_log["buffer"],
            "health": h_now, "probes": p_now, "probes_fresh": do_probe,
        })

    del opt, scaler, buf_naive
    gc.collect()
    torch.cuda.empty_cache()

    end_ft = h1.measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000 + seed * 100)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    summ = p12.summarize_phase1(rows)
    summ["total_mpc_s"] = 0.0
    summ["total_monitor_s"] = cum_monitor_s
    summ["t_zref_gpu_s"] = 0.0
    summ["mean_finetune20"] = end_ft["mean_finetune20"]
    summ["total_wall_s"] = perf_counter() - t0

    core.atomic_json(out_path, {
        "stream": stream_tag, "seed": seed, "arm": arm_name,
        "kind": "RandSpread_Streaming", "use_replay50": use_replay50,
        "target_updates": target_updates, "steps_per_blk": steps_per_blk, **meta_extra,
        "summary": summ, "init_finetune20": init_ft, "endpoint_finetune20": end_ft, "rows": rows,
    })
    e = rows[-1]
    ft0, ft1 = init_ft["mean_finetune20"] * 100.0, end_ft["mean_finetune20"] * 100.0
    print(
        f"  [{stream_tag} s{seed}] DONE {arm_name:<20} upd={e['cum_updates']:4d} | "
        f"cR={e['health']['centered_rank']:5.1f} cka={e['health']['cka_drift']:.3f} | "
        f"Lin={e['probes']['mean_linear']*100:5.2f}% kNN={e['probes']['mean_knn']*100:5.2f}% | "
        f"FT20={ft1:5.2f}% ({ft1-ft0:+.2f}pp) ({summ['total_wall_s']/60:.1f}m)",
        flush=True,
    )


def run_seed_group(stream_tag: str, seed: int, workers: int) -> None:
    fold = "s16" if stream_tag == "s16" else "p121"
    pe = 2 if stream_tag == "s16" else 5
    main_dir = mb.OUT_MAIN / f"{fold}_s{seed}"
    names = ("rand_upd_rep0", "rand_comp_rep0", "rand_upd_rep50", "rand_comp_rep50")
    if all((main_dir / f"{n}.json").exists() for n in names):
        print(f"[{stream_tag} s{seed}] All 4 rand-spread arms complete — skipping.", flush=True)
        return

    u_r5, u_comp, ovh_s, n_act = mb.get_r5_targets(stream_tag, seed)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        stream, loader, ev, plant, init_h, init_p, init_ft = mb.load_light_seed_bundle(pool, stream_tag, seed)
        common = dict(
            stream_tag=stream_tag, seed=seed, stream=stream, loader=loader, evaluator=ev,
            initial_plant=plant, init_h=init_h, init_p=init_p, init_ft=init_ft, probe_every=pe,
        )
        specs = [
            ("rand_upd_rep0",   u_r5,   False, {"r5_ref_updates": u_r5, "r5_active_blocks": n_act}),
            ("rand_comp_rep0",  u_comp, False, {"r5_ref_updates": u_r5, "r5_active_blocks": n_act, "r5_ovh_s_rtx2080": ovh_s}),
            ("rand_upd_rep50",  u_r5,   True,  {"r5_ref_updates": u_r5, "r5_active_blocks": n_act}),
            ("rand_comp_rep50", u_comp, True,  {"r5_ref_updates": u_r5, "r5_active_blocks": n_act, "r5_ovh_s_rtx2080": ovh_s}),
        ]
        for arm_name, u_tgt, use_rep, meta in specs:
            run_rand_spread_arm(
                out_path=main_dir / f"{arm_name}.json",
                arm_name=arm_name,
                target_updates=u_tgt,
                use_replay50=use_rep,
                meta_extra=meta,
                **common,
            )
            gc.collect()
            torch.cuda.empty_cache()
        del stream, loader, ev, plant, common
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=("all", "t4", "rtx2080"), default="all")
    args = ap.parse_args()

    core.set_determinism()
    torch.set_num_threads(1)
    t_all = perf_counter()
    print(
        f"Starting 3-Seed Rand-Spread Streaming Baselines (role={args.role}) at {datetime.now().isoformat(timespec='seconds')} "
        f"on {torch.cuda.get_device_name(0)}",
        flush=True,
    )
    if args.role == "all":
        for st, sd in [("s16", 1), ("s16", 2), ("s16", 3), ("P121", 1), ("P121", 2), ("P121", 3)]:
            run_seed_group(st, sd, workers=4)
    elif args.role == "rtx2080":
        for st, sd in [("P121", 1), ("P121", 2), ("s16", 1)]:
            run_seed_group(st, sd, workers=2)
    else:
        for st, sd in [("s16", 2), ("s16", 3), ("P121", 3)]:
            run_seed_group(st, sd, workers=4)
    print(f"\nRAND_SPREAD_ROLE_{args.role.upper()}_DONE in {(perf_counter() - t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
