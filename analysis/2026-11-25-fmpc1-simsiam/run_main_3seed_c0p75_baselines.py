"""3-Seed Distilled Main Comparison Suite (`sat = 1, c = 0.75, M = 128`, Seeds 1-3, Both `P1.2.1` & `s16`).

Completes all missing runs for the streamlined 6-arm main comparison:
  1. Full Pass (0% Replay)              [already done Seeds 1-3 on both streams]
  2. Full Pass + 50% Uniform Replay     [`full_replay50`: full updates, B_buf=256 naive reservoir, r=0.50 post-Blk0]
  3. Ours w/o Health (Feedforward)      [`r4_nosat_c0p75`: Seeds 1-2 done; completes Seed 3]
  4. Ours (Health-Guided, c=0.75, sat=1)[`r5_nosat_c0p75`: Seeds 1-2 done; completes Seed 3]
  5. IID Shuffled (Update-Matched)      [`iid_upd_match`: exact stream frames IID-shuffled, exact R5 updates]
  6. IID Shuffled (Compute-Matched)     [`iid_comp_match`: exact stream frames IID-shuffled, R5 updates + overhead eq.]

Supports clean zero-overlap dual-GPU split via `--role`:
  --role t4      : s16 s3 (R5, R4, full_rep, iid_upd, iid_comp) + P121 s3 (all 5) + s16/P121 s1-2 (full_rep)
  --role rtx2080 : P121 s1-2 (iid_upd, iid_comp) + s16 s1-2 (iid_upd, iid_comp)

All runs save atomically with skip-if-exists (zero .pt saved).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gc
import json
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
import run_fmpc2 as f2
import run_fmpc3_p121_5seed as p5
import run_fmpc3_s16_5seed as s16
import run_h1_3metric_5seed as h1
import run_t4_final_consolidation_5seed as fin
import run_t4_overnight_ablations_abc as abc


OUT_MAIN = fin.OUT_BASE / "main_3seed_c0p75"
SEC_PER_UPDATE_RTX2080 = 0.715


def load_light_seed_bundle(pool: ThreadPoolExecutor, stream_tag: str, seed: int):
    """Loads stream + evaluator + initial plant WITHOUT running z_ref (for Full+Replay & IID baselines)."""
    if stream_tag == "s16":
        stream = core.build_dwell_stream(seed=seed, smoke=False)
        loader = core.ImageLoader(pool, stream["image_names"], cache_limit=1024)
    else:
        _, stream = p5.build_p121_stream_for_seed(pool, seed)
        loader = core.ImageLoader(pool, stream["image_names"], cache_limit=1024)

    evaluator = core.FMPC1Evaluator(pool, stream, smoke=False)
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    initial_plant = core.pack_plant(model, opt, scaler)
    init_h = evaluator.measure_health(model)
    init_p = evaluator.measure_probes(model)
    init_ft = h1.measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000 + seed * 100)
    del model, opt, scaler
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[{stream_tag} s{seed}] Loaded light bundle (no z_ref needed).", flush=True)
    return stream, loader, evaluator, initial_plant, init_h, init_p, init_ft


def get_r5_targets(stream_tag: str, seed: int) -> tuple[int, int, float, int]:
    """Read realized R5 (sat=1, c=0.75) updates & active blocks to compute exact Update- and Compute-Matched budgets."""
    fold = "s16" if stream_tag == "s16" else "p121"
    r5_path = abc.OUT_ABC / f"{fold}_s{seed}" / "r5_nosat_c0p75.json"
    if not r5_path.exists():
        raise FileNotFoundError(f"Missing R5 reference run needed for IID matching: {r5_path}")
    d = json.loads(r5_path.read_text(encoding="utf-8"))
    rows = d["rows"]
    u_r5 = int(rows[-1]["cum_updates"])
    n_act = sum(1 for r in rows[1:] if int(r.get("updates", r.get("action", {}).get("updates", 0))) > 0)
    is_s16 = (stream_tag == "s16")
    z_flt_s = (5.7 + 0.4) if is_s16 else (20.2 + 1.4)
    mon_s = n_act * (3.35 / 9.0)
    ovh_s = z_flt_s + mon_s
    u_comp = u_r5 + int(round(ovh_s / SEC_PER_UPDATE_RTX2080))
    return u_r5, u_comp, ovh_s, n_act


def run_full_replay50(
    *,
    out_path: Path,
    stream_tag: str,
    seed: int,
    stream: dict[str, Any],
    loader: core.ImageLoader,
    evaluator: core.FMPC1Evaluator,
    initial_plant: dict[str, Any],
    init_h: dict[str, Any],
    init_p: dict[str, Any],
    init_ft: dict[str, float],
    probe_every: int,
) -> None:
    """Streaming Full Pass (every block's full minibatch count) + 50% Uniform Reservoir Replay (B_buf=256)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"[{stream_tag} s{seed}] Skipping completed: full_replay50", flush=True)
        return

    t0 = perf_counter()
    n_blocks = len(stream["blocks"])
    print(f"\n[{stream_tag} s{seed}] Running full_replay50 (Full Pass + 50% Uniform Replay)", flush=True)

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

        u_req = len(blk_info["batches"])
        r_req = 0.0 if k == 0 else 0.50

        step_log = fin.execute_subsampled_block(
            model, opt, scaler, None, buf_naive, u_req,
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
        if do_probe or (k == n_blocks - 1):
            t_m0 = perf_counter()
            h_now = evaluator.measure_health(model)
            cum_monitor_s += perf_counter() - t_m0
        else:
            h_now = cur_h
        p_now = evaluator.measure_probes(model) if do_probe else rows[-1]["probes"]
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
        "stream": stream_tag, "seed": seed, "arm": "full_replay50",
        "kind": "FullPass_UnifRep50", "replay_ratio": 0.50,
        "summary": summ, "init_finetune20": init_ft, "endpoint_finetune20": end_ft, "rows": rows,
    })
    e = rows[-1]
    ft0, ft1 = init_ft["mean_finetune20"] * 100.0, end_ft["mean_finetune20"] * 100.0
    print(
        f"  [{stream_tag} s{seed}] DONE full_replay50            upd={e['cum_updates']:4d} | "
        f"cR={e['health']['centered_rank']:5.1f} cka={e['health']['cka_drift']:.3f} | "
        f"Lin={e['probes']['mean_linear']*100:5.2f}% kNN={e['probes']['mean_knn']*100:5.2f}% | "
        f"FT20={ft1:5.2f}% ({ft1-ft0:+.2f}pp) ({summ['total_wall_s']/60:.1f}m)",
        flush=True,
    )


def run_iid_shuffled(
    *,
    out_path: Path,
    arm_name: str,
    stream_tag: str,
    seed: int,
    target_updates: int,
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
    """Non-causal IID Shuffled Oracle over the EXACT stream frames, executing `target_updates` batches
    distributed evenly across the T macro-blocks so trajectories align directly on block index k."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"[{stream_tag} s{seed}] Skipping completed: {arm_name}", flush=True)
        return

    t0 = perf_counter()
    n_blocks = len(stream["blocks"])
    print(f"\n[{stream_tag} s{seed}] Running {arm_name} (IID Shuffled, target_updates={target_updates})", flush=True)

    # Collect exact stream frames: list of (img_id, jitter_bool)
    all_frames: list[tuple[int, bool]] = []
    for blk_info in stream["blocks"]:
        jits = blk_info.get("jittered", [False] * len(blk_info["batches"]))
        for ids, jit in zip(blk_info["batches"], jits, strict=True):
            for idx in ids:
                all_frames.append((int(idx), bool(jit)))

    n_frames = len(all_frames)
    shuf_rng = np.random.default_rng(880_000 + seed * 1009 + (17 if stream_tag == "s16" else 53))
    perm = shuf_rng.permutation(n_frames)

    # Distribute target_updates evenly across n_blocks (integer floor + uniformly spaced +1 remainder)
    base_u = target_updates // n_blocks
    rem_u = target_updates % n_blocks
    steps_per_blk = [base_u for _ in range(n_blocks)]
    if rem_u > 0:
        for j in np.linspace(0, n_blocks - 1, rem_u, dtype=int):
            steps_per_blk[int(j)] += 1
    assert sum(steps_per_blk) == target_updates

    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(initial_plant, model, opt, scaler)

    seed_mult = 0 if (stream_tag == "P121" and seed == 1) else seed * 1_000_000
    rows: list[dict[str, Any]] = [
        {
            "block": 0, "regime": -1, "mode": "init",
            "cum_updates": 0, "cum_train_s": 0.0, "cum_filter_s": 0.0, "cum_mpc_s": 0.0, "cum_monitor_s": 0.0,
            "health": init_h, "probes": init_p, "buffer": {"size": 0},
        }
    ]
    cur_h = init_h
    cum_updates = 0
    cum_train_s = cum_monitor_s = 0.0
    frame_cursor = 0

    for k in range(n_blocks):
        n_steps = steps_per_blk[k]
        losses: list[float] = []
        t_tr0 = perf_counter()
        for step_i in range(n_steps):
            bs = core.BATCH_SIZE
            if frame_cursor + bs <= n_frames:
                sel = perm[frame_cursor : frame_cursor + bs]
                frame_cursor += bs
            else:
                # Wrap cleanly if target_updates ever exceeds 1 full epoch
                part1 = perm[frame_cursor:]
                perm = shuf_rng.permutation(n_frames)
                need = bs - len(part1)
                sel = np.concatenate([part1, perm[:need]])
                frame_cursor = need

            ids = [all_frames[int(p)][0] for p in sel]
            jflags = [all_frames[int(p)][1] for p in sel]
            if len(loader.cache_order) + len(ids) >= loader.cache_limit:
                loader.cache.clear()
                loader.cache_order.clear()
            step_u8 = loader.decode_uint8(ids, jitter=False, seed=0)
            if any(jflags):
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(20260000 + seed * 100_000 + k * 1000 + step_i)
                    out_imgs = []
                    for img, jf in zip(step_u8, jflags, strict=True):
                        if jf:
                            fimg = loader.dwell_jitter(img.float().div_(255.0))
                            out_imgs.append((fimg.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8))
                        else:
                            out_imgs.append(img)
                    step_u8 = torch.stack(out_imgs)

            batch_f = step_u8.to(core.DEVICE, non_blocking=True).float().div_(255.0)
            lv, _ = core.e202a.train(model, opt, scaler, batch_f, 500_000 + seed_mult + k * 1000 + step_i, native=False)
            losses.append(lv)
        if n_steps > 0:
            torch.cuda.synchronize()
            cum_train_s += perf_counter() - t_tr0
        cum_updates += n_steps

        do_probe = ((k + 1) % probe_every == 0) or (k == n_blocks - 1)
        if (do_probe or (k == n_blocks - 1)) and n_steps > 0:
            t_m0 = perf_counter()
            h_now = evaluator.measure_health(model)
            cum_monitor_s += perf_counter() - t_m0
        else:
            h_now = cur_h
        p_now = evaluator.measure_probes(model) if do_probe else rows[-1]["probes"]
        cur_h = h_now

        rows.append({
            "block": k + 1, "regime": -1, "mode": "iid_shuffled",
            "action": {"updates": n_steps, "replay": 0.0}, "updates": n_steps,
            "cum_updates": cum_updates,
            "cum_train_s": cum_train_s, "cum_filter_s": 0.0, "cum_mpc_s": 0.0, "cum_monitor_s": cum_monitor_s,
            "mean_loss": float(np.mean(losses)) if losses else None, "buffer": {"size": 0},
            "health": h_now, "probes": p_now, "probes_fresh": do_probe,
        })
        if (k + 1) % 10 == 0:
            gc.collect()

    del opt, scaler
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
        "kind": "IID_Shuffled", "target_updates": target_updates, **meta_extra,
        "summary": summ, "init_finetune20": init_ft, "endpoint_finetune20": end_ft, "rows": rows,
    })
    e = rows[-1]
    ft0, ft1 = init_ft["mean_finetune20"] * 100.0, end_ft["mean_finetune20"] * 100.0
    print(
        f"  [{stream_tag} s{seed}] DONE {arm_name:<24} upd={e['cum_updates']:4d} | "
        f"cR={e['health']['centered_rank']:5.1f} cka={e['health']['cka_drift']:.3f} | "
        f"Lin={e['probes']['mean_linear']*100:5.2f}% kNN={e['probes']['mean_knn']*100:5.2f}% | "
        f"FT20={ft1:5.2f}% ({ft1-ft0:+.2f}pp) ({summ['total_wall_s']/60:.1f}m)",
        flush=True,
    )


def run_t4_role() -> None:
    # 1) Complete Seed 3 for BOTH s16 and P121: R5 & R4 (sat=1, c=0.75) + full_replay50 + iid_upd + iid_comp
    for stream_tag, fold, pe in [("s16", "s16", 2), ("P121", "p121", 5)]:
        sd = 3
        abc_dir = abc.OUT_ABC / f"{fold}_s{sd}"
        main_dir = OUT_MAIN / f"{fold}_s{sd}"
        need_r5_r4 = not ((abc_dir / "r5_nosat_c0p75.json").exists() and (abc_dir / "r4_nosat_c0p75.json").exists())
        need_base = not all((main_dir / f"{n}.json").exists() for n in ("full_replay50", "iid_upd_match", "iid_comp_match"))
        if not (need_r5_r4 or need_base):
            print(f"[{stream_tag} s{sd}] All Seed-3 runs complete — skipping.", flush=True)
            continue

        with ThreadPoolExecutor(max_workers=4) as pool:
            if need_r5_r4:
                bundle = fin.load_subsampled_seed_bundle(pool, stream_tag, sd)
                stream, s_idx, z_sub, t_zref, loader, ev, plant, init_h, init_p, init_ft, tau = bundle
                common_ab = dict(
                    stream_tag=stream_tag, seed=sd, stream=stream, sub_idx_by_blk=s_idx, z_sub_by_blk=z_sub,
                    t_zref_gpu=t_zref, loader=loader, evaluator=ev, initial_plant=plant,
                    init_h=init_h, init_p=init_p, init_ft=init_ft, tau_dedup=tau, probe_every=pe,
                )
                abc.run_ablation_arm(
                    out_path=abc_dir / "r5_nosat_c0p75.json", arm_name="r5_nosat_c0p75",
                    use_health=True, cold_start=False, use_sat_scale=False, compute_cost=0.75, **common_ab,
                )
                abc.run_ablation_arm(
                    out_path=abc_dir / "r4_nosat_c0p75.json", arm_name="r4_nosat_c0p75",
                    use_health=False, cold_start=False, use_sat_scale=False, compute_cost=0.75, **common_ab,
                )
                del s_idx, z_sub, common_ab
            else:
                stream, loader, ev, plant, init_h, init_p, init_ft = load_light_seed_bundle(pool, stream_tag, sd)

            u_r5, u_comp, ovh_s, n_act = get_r5_targets(stream_tag, sd)
            common_lt = dict(
                stream_tag=stream_tag, seed=sd, stream=stream, loader=loader, evaluator=ev,
                initial_plant=plant, init_h=init_h, init_p=init_p, init_ft=init_ft, probe_every=pe,
            )
            run_full_replay50(out_path=main_dir / "full_replay50.json", **common_lt)
            run_iid_shuffled(
                out_path=main_dir / "iid_upd_match.json", arm_name="iid_upd_match",
                target_updates=u_r5, meta_extra={"r5_ref_updates": u_r5, "r5_active_blocks": n_act}, **common_lt,
            )
            run_iid_shuffled(
                out_path=main_dir / "iid_comp_match.json", arm_name="iid_comp_match",
                target_updates=u_comp,
                meta_extra={"r5_ref_updates": u_r5, "r5_active_blocks": n_act, "r5_ovh_s_rtx2080": ovh_s},
                **common_lt,
            )
            del stream, loader, ev, plant, common_lt
            gc.collect()
            torch.cuda.empty_cache()

    # 2) Full Pass + 50% Uniform Replay for Seeds 1-2 on BOTH s16 and P121
    for stream_tag, fold, pe in [("s16", "s16", 2), ("P121", "p121", 5)]:
        for sd in (1, 2):
            out_p = OUT_MAIN / f"{fold}_s{sd}" / "full_replay50.json"
            if out_p.exists():
                print(f"[{stream_tag} s{sd}] Skipping completed: full_replay50", flush=True)
                continue
            with ThreadPoolExecutor(max_workers=4) as pool:
                stream, loader, ev, plant, init_h, init_p, init_ft = load_light_seed_bundle(pool, stream_tag, sd)
                run_full_replay50(
                    out_path=out_p, stream_tag=stream_tag, seed=sd, stream=stream, loader=loader, evaluator=ev,
                    initial_plant=plant, init_h=init_h, init_p=init_p, init_ft=init_ft, probe_every=pe,
                )
                del stream, loader, ev, plant
                gc.collect()
                torch.cuda.empty_cache()


def run_rtx2080_role() -> None:
    # IID Shuffled (Update-Matched + Compute-Matched) on P121 Seeds 1-2 and s16 Seeds 1-2
    for stream_tag, fold, pe in [("P121", "p121", 5), ("s16", "s16", 2)]:
        for sd in (1, 2):
            main_dir = OUT_MAIN / f"{fold}_s{sd}"
            if (main_dir / "iid_upd_match.json").exists() and (main_dir / "iid_comp_match.json").exists():
                print(f"[{stream_tag} s{sd}] Both IID baselines already complete — skipping.", flush=True)
                continue
            u_r5, u_comp, ovh_s, n_act = get_r5_targets(stream_tag, sd)
            with ThreadPoolExecutor(max_workers=2) as pool:
                stream, loader, ev, plant, init_h, init_p, init_ft = load_light_seed_bundle(pool, stream_tag, sd)
                common_lt = dict(
                    stream_tag=stream_tag, seed=sd, stream=stream, loader=loader, evaluator=ev,
                    initial_plant=plant, init_h=init_h, init_p=init_p, init_ft=init_ft, probe_every=pe,
                )
                run_iid_shuffled(
                    out_path=main_dir / "iid_upd_match.json", arm_name="iid_upd_match",
                    target_updates=u_r5, meta_extra={"r5_ref_updates": u_r5, "r5_active_blocks": n_act}, **common_lt,
                )
                run_iid_shuffled(
                    out_path=main_dir / "iid_comp_match.json", arm_name="iid_comp_match",
                    target_updates=u_comp,
                    meta_extra={"r5_ref_updates": u_r5, "r5_active_blocks": n_act, "r5_ovh_s_rtx2080": ovh_s},
                    **common_lt,
                )
                del stream, loader, ev, plant, common_lt
                gc.collect()
                torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=("t4", "rtx2080"), required=True)
    args = ap.parse_args()

    core.set_determinism()
    torch.set_num_threads(1)
    t_all = perf_counter()
    print(
        f"Starting 3-Seed Main Baselines (role={args.role}) at {datetime.now().isoformat(timespec='seconds')} "
        f"on {torch.cuda.get_device_name(0)}",
        flush=True,
    )
    if args.role == "t4":
        run_t4_role()
    else:
        run_rtx2080_role()
    print(f"\nMAIN_3SEED_ROLE_{args.role.upper()}_DONE in {(perf_counter() - t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
