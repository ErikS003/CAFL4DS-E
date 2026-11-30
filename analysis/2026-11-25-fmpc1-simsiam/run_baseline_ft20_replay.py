"""Fast Deterministic Baseline Replay for 5-Seed Endpoint `finetune20` (exact cafl4ds recipe).

Replays the 5 Ladder Milestone baselines WITHOUT intermediate probes or health monitoring
(pure training + endpoint verification probes + endpoint 5-task `finetune20`), using exact
saved `(a_k, r_k)` schedules for `R4` and `R5b` and exact RNG conventions for every seed/arm:
  - R0 : `accept_all` (s16) / `accept_all_1747` (P1.2.1)
  - R2 : `uniform_replay50` (s16) / `uniform_replay50_660` (P1.2.1)
  - R3b: `openloop_dedup_res_192` (s16) / `openloop_dedup_res_660` (P1.2.1)
  - R4 : `telemetry_only_mpc` (both)
  - R5b: `closedloop_mpc_v3` (both)

Supports parallel multi-GPU splitting via `--jobs`, e.g.:
  RTX 2080 : --jobs "s16:1,2,3,4,5;p121:1,2,3"
  Tesla T4 : --jobs "p121:4,5"
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gc
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

import fmpc1_core as core
import run_fmpc2 as f2
import run_fmpc3 as f3
import run_fmpc3_p121_5seed as p5
import run_fmpc3_s16_5seed as s16
import run_h1_3metric_5seed as h1


S16_ARMS = (
    "accept_all",
    "uniform_replay50",
    "openloop_dedup_res_192",
    "telemetry_only_mpc",
    "closedloop_mpc_v3",
)

P121_ARMS = (
    "accept_all_1747",
    "uniform_replay50_660",
    "openloop_dedup_res_660",
    "telemetry_only_mpc",
    "closedloop_mpc_v3",
)


def saved_receipt_path(stream_tag: str, seed: int, arm: str) -> Path:
    if stream_tag == "s16":
        r = s16.seed_root(seed)
        if arm == "accept_all":
            return (r / "phase1" / f"{arm}.json") if seed == 1 else (r / "ablation" / f"{arm}.json")
        if arm == "uniform_replay50":
            return (r / "phase1" / f"{arm}.json") if seed == 1 else (r / "fmpc3" / f"{arm}.json")
        if arm == "openloop_dedup_res_192":
            return (r / "fmpc2" / f"{arm}.json") if seed == 1 else (r / "fmpc3" / f"{arm}.json")
        if arm == "telemetry_only_mpc":
            return r / "ablation" / f"{arm}.json"
        return r / "fmpc3" / f"{arm}.json"
    else:
        r = p5.seed_root(seed)
        if arm in ("uniform_replay50_660", "telemetry_only_mpc"):
            return r / "ablation" / f"{arm}.json"
        if arm == "openloop_dedup_res_660" and seed == 1:
            return r / "fmpc2" / f"{arm}.json"
        return r / "fmpc3" / f"{arm}.json"


def ft20_out_path(stream_tag: str, seed: int, arm: str) -> Path:
    r = s16.seed_root(seed) if stream_tag == "s16" else p5.seed_root(seed)
    return r / "ft20" / f"{arm}.json"


def seed_conventions(stream_tag: str, seed: int, arm: str) -> tuple[int, int]:
    """Return exact (buf_seed, seed_mult) matching the original saved receipt."""
    if stream_tag == "P121":
        if seed == 1:
            return 202604, 0
        return 202604 + seed * 100, seed * 1_000_000
    else:
        if seed == 1 and arm in ("accept_all", "uniform_replay50", "openloop_dedup_res_192", "closedloop_mpc_v3"):
            return 202604, 0
        return 202604 + seed * 100, seed * 1_000_000


def replay_one_arm(
    *,
    stream_tag: str,
    seed: int,
    arm: str,
    stream: dict[str, Any],
    zref_by_block: list[torch.Tensor] | None,
    loader: core.ImageLoader,
    evaluator: core.FMPC1Evaluator,
    initial_plant: dict[str, Any],
    init_ft: dict[str, float],
    tau_dedup: float,
) -> None:
    out_path = ft20_out_path(stream_tag, seed, arm)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"[{stream_tag} s{seed}] Skipping completed FT20 replay: {arm}", flush=True)
        return

    src_path = saved_receipt_path(stream_tag, seed, arm)
    saved = core.read_json(src_path) if src_path.exists() else None
    saved_end_lin = float(saved["rows"][-1]["probes"]["mean_linear"]) * 100.0 if saved else None
    saved_end_knn = float(saved["rows"][-1]["probes"]["mean_knn"]) * 100.0 if saved else None
    saved_sched = (
        [(int(r["action"]["updates"]), float(r["action"]["replay"])) for r in saved["rows"][1:]]
        if saved is not None
        else None
    )

    buf_seed, seed_mult = seed_conventions(stream_tag, seed, arm)
    t0 = perf_counter()
    print(f"\n[{stream_tag} s{seed}] Fast-replaying {arm} (buf_seed={buf_seed}, mult={seed_mult})", flush=True)
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(initial_plant, model, opt, scaler)

    buf_naive = None
    buf_dedup = None
    if arm in ("uniform_replay50", "uniform_replay50_660"):
        buf_naive = core.StreamingFilterBuffer(capacity=core.BUFFER_CAPACITY, mode="uniform", seed=buf_seed)
    elif arm in ("openloop_dedup_res_192", "openloop_dedup_res_660", "telemetry_only_mpc", "closedloop_mpc_v3"):
        buf_dedup = f2.DedupReservoirBuffer(capacity=core.BUFFER_CAPACITY, dedup_threshold=tau_dedup, seed=buf_seed)

    cum_updates = 0
    for blk_info in stream["blocks"]:
        k = int(blk_info["block"])
        if stream_tag == "s16":
            all_imgs = s16.decode_s16_block(loader, blk_info, seed)
        else:
            flat_ids = [idx for ids in blk_info["batches"] for idx in ids]
            all_imgs = loader.decode_uint8(flat_ids, jitter=False, seed=0)

        aug_base = 500_000 + seed_mult + k * 1000
        sel_seed = 600_000 + seed_mult + k * 1000

        if arm in ("accept_all", "accept_all_1747"):
            batches = blk_info["batches"]
            pos = 0
            for b_i, b_ids in enumerate(batches):
                n_b = len(b_ids)
                batch_f = all_imgs[pos : pos + n_b].to(core.DEVICE, non_blocking=True).float().div_(255.0)
                pos += n_b
                core.e202a.train(model, opt, scaler, batch_f, aug_base + b_i, native=False)
            cum_updates += len(batches)

        elif arm in ("uniform_replay50", "uniform_replay50_660"):
            assert buf_naive is not None
            n_steps = 12
            sel_rng = np.random.default_rng(sel_seed)
            n_rep, n_cur = 16, 16
            need = min(len(all_imgs), n_steps * n_cur)
            perm_idx = sel_rng.permutation(len(all_imgs))[:need]
            for s_i in range(n_steps):
                cur_u8 = all_imgs[perm_idx[s_i * n_cur : (s_i + 1) * n_cur]]
                if len(cur_u8) < n_cur:
                    pad = sel_rng.choice(len(all_imgs), size=n_cur - len(cur_u8), replace=False)
                    cur_u8 = torch.cat([cur_u8, all_imgs[pad]], dim=0)
                if len(buf_naive.images) >= 8:
                    rep_u8 = buf_naive.sample_replay(n_rep)
                    assert rep_u8 is not None
                    step_u8 = torch.cat([cur_u8, rep_u8], dim=0)
                else:
                    extra = sel_rng.choice(len(all_imgs), size=core.BATCH_SIZE - len(cur_u8), replace=False)
                    step_u8 = torch.cat([cur_u8, all_imgs[extra]], dim=0)
                batch_f = step_u8.to(core.DEVICE, non_blocking=True).float().div_(255.0)
                core.e202a.train(model, opt, scaler, batch_f, aug_base + s_i, native=False)
            assert zref_by_block is not None
            buf_naive.ingest_block(all_imgs, zref_by_block[k], int(blk_info["regime"]))
            cum_updates += n_steps

        else:
            assert buf_dedup is not None and zref_by_block is not None
            z_ref = zref_by_block[k]
            scores, telemetry, t_flt = p5.score_from_cached_zref(z_ref, buf_dedup)
            if arm in ("openloop_dedup_res_192", "openloop_dedup_res_660"):
                u_k, r_k = 12, 0.50
            else:
                assert saved_sched is not None, f"Missing saved schedule for {src_path}"
                u_k, r_k = saved_sched[k]
            action = {"updates": int(u_k), "replay": float(r_k), "filter": "dedup_reservoir", "alpha": 0.5}
            precomp = (all_imgs, z_ref, scores, telemetry, 0.0, t_flt)
            step_log = f3.execute_dedup_block_fast(
                model, opt, scaler, buf_dedup, blk_info, action,
                aug_seed_base=aug_base, select_seed=sel_seed, precomputed=precomp,
            )
            del precomp
            cum_updates += int(step_log["updates"])

        del all_imgs
        if (k + 1) % 10 == 0:
            gc.collect()

    torch.cuda.synchronize()
    del buf_naive, buf_dedup
    gc.collect()

    # Endpoint probe fidelity check + 5-task endpoint finetune20
    del opt, scaler
    gc.collect()
    torch.cuda.empty_cache()
    rep_probes = evaluator.measure_probes(model)
    rep_lin = float(rep_probes["mean_linear"]) * 100.0
    rep_knn = float(rep_probes["mean_knn"]) * 100.0
    d_lin = (rep_lin - saved_end_lin) if saved_end_lin is not None else None
    d_knn = (rep_knn - saved_end_knn) if saved_end_knn is not None else None

    end_ft = h1.measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000 + seed * 100)
    wall_s = perf_counter() - t0

    del model
    gc.collect()
    torch.cuda.empty_cache()

    ft0 = float(init_ft["mean_finetune20"]) * 100.0
    ft1 = float(end_ft["mean_finetune20"]) * 100.0
    core.atomic_json(out_path, {
        "stream": stream_tag,
        "seed": seed,
        "arm": arm,
        "cum_updates": cum_updates,
        "init_finetune20": init_ft,
        "endpoint_finetune20": end_ft,
        "replayed_probes": rep_probes,
        "saved_end_lin": saved_end_lin,
        "saved_end_knn": saved_end_knn,
        "replay_lin_diff_pp": d_lin,
        "replay_knn_diff_pp": d_knn,
        "wall_s": wall_s,
    })
    d_str = f" (ΔLin={d_lin:+.2f}, ΔkNN={d_knn:+.2f})" if d_lin is not None else ""
    print(
        f"  [{stream_tag} s{seed}] DONE {arm:<24} upd={cum_updates:4d} | "
        f"Lin={rep_lin:5.2f}% kNN={rep_knn:5.2f}%{d_str} | "
        f"FT20={ft1:5.2f}% (d={ft1-ft0:+.2f}pp) ({wall_s/60:.1f}m)",
        flush=True,
    )


def run_stream_seed(stream_tag: str, seed: int) -> None:
    arms = S16_ARMS if stream_tag == "s16" else P121_ARMS
    if all(ft20_out_path(stream_tag, seed, a).exists() for a in arms):
        print(f"[{stream_tag} FT20 Seed {seed}] All {len(arms)} baseline arms complete — skipping.", flush=True)
        return

    print(f"\n==================== {stream_tag} BASELINE FT20 REPLAY SEED {seed} ====================", flush=True)
    ref_3m = (s16.seed_root(seed) if stream_tag == "s16" else p5.seed_root(seed)) / "ablation" / "mpc_h1_3metric.json"
    ref_init_ft = core.read_json(ref_3m)["init_finetune20"] if ref_3m.exists() else None

    with ThreadPoolExecutor(max_workers=4) as pool:
        if stream_tag == "s16":
            stream = core.build_dwell_stream(seed=seed, smoke=False)
            loader = core.ImageLoader(pool, stream["image_names"], cache_limit=2048)
        else:
            design, stream = p5.build_p121_stream_for_seed(pool, seed)
            loader = core.ImageLoader(pool, stream["image_names"], cache_limit=1024)

        evaluator = core.FMPC1Evaluator(pool, stream, smoke=False)
        model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
        initial_plant = core.pack_plant(model, opt, scaler)
        init_ft = (
            ref_init_ft
            if ref_init_ft is not None
            else h1.measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000 + seed * 100)
        )
        print(f"[{stream_tag} FT20 Seed {seed}] Step-0 Frozen DINO FT20 = {init_ft['mean_finetune20']*100:.2f}%", flush=True)

        # Cache z_ref once per seed (shared across R2, R3b, R4, R5b!)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        if stream_tag == "s16":
            b0_imgs = s16.decode_s16_block(loader, stream["blocks"][0], seed)
            b0_raw = core.embed_uint8(model, b0_imgs, batch_size=32)
            ref_origin_mean = b0_raw[:128].mean(dim=0)
            b0_zref = core.center_normalize(b0_raw, ref_origin_mean)
            sim0 = b0_zref @ b0_zref.T
            sim0.fill_diagonal_(-1.0)
            tau_dedup = 0.5 * (float(np.percentile(sim0.amax(dim=1).numpy(), 99)) + 1.0)
            zref_by_block = [b0_zref]
            del b0_imgs, b0_raw, sim0
            for blk_info in stream["blocks"][1:]:
                imgs = s16.decode_s16_block(loader, blk_info, seed)
                zref_by_block.append(core.center_normalize(core.embed_uint8(model, imgs, batch_size=32), ref_origin_mean))
                del imgs
        else:
            b0_ids = [idx for batch in stream["blocks"][0]["batches"] for idx in batch]
            b0_imgs = loader.decode_uint8(b0_ids, jitter=False, seed=0)
            b0_raw = core.embed_uint8(model, b0_imgs, batch_size=32)
            ref_origin_mean = b0_raw[:128].mean(dim=0)
            b0_zref = core.center_normalize(b0_raw, ref_origin_mean)
            tau_dedup = float(design["tau_dedup"])
            zref_by_block = [b0_zref]
            del b0_imgs, b0_raw
            for blk_info in stream["blocks"][1:]:
                flat_ids = [idx for ids in blk_info["batches"] for idx in ids]
                imgs = loader.decode_uint8(flat_ids, jitter=False, seed=0)
                zref_by_block.append(core.center_normalize(core.embed_uint8(model, imgs, batch_size=32), ref_origin_mean))
                del imgs
        del model, opt, scaler
        gc.collect()
        torch.cuda.empty_cache()

        for arm in arms:
            replay_one_arm(
                stream_tag=stream_tag, seed=seed, arm=arm, stream=stream,
                zref_by_block=zref_by_block, loader=loader, evaluator=evaluator,
                initial_plant=initial_plant, init_ft=init_ft, tau_dedup=tau_dedup,
            )

        del zref_by_block, loader, evaluator, initial_plant
        gc.collect()
        torch.cuda.empty_cache()


def parse_jobs(spec: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for part in spec.split(";"):
        part = part.strip()
        if not part:
            continue
        tag, seeds_s = part.split(":")
        tag_norm = "s16" if tag.strip().lower() == "s16" else "P121"
        for s in seeds_s.split(","):
            s = s.strip()
            if s:
                out.append((tag_norm, int(s)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=str, default="s16:1,2,3,4,5;p121:1,2,3,4,5")
    args = parser.parse_args()

    core.set_determinism()
    torch.set_num_threads(1)
    jobs = parse_jobs(args.jobs)
    t0 = perf_counter()
    print(f"Baseline FT20 Replay starting {len(jobs)} seed-jobs: {jobs}", flush=True)
    for tag, sd in jobs:
        run_stream_seed(tag, sd)
    print(f"\nALL REQUESTED BASELINE FT20 JOBS COMPLETE in {(perf_counter()-t0)/60:.2f} min ({datetime.now().isoformat(timespec='seconds')})", flush=True)


if __name__ == "__main__":
    main()
