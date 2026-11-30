"""Phase A: 7-Rung Incremental Architecture Buildup Ladder on s16 Dwell-Skewed Stream (5 Seeds).

Justifies every architectural component of FMPC-3 by adding ONE mechanism at a time on the exact
same 5 seeds, Step-0 plant, cached frozen z_ref, RNG schedules, and probe checkpoints as
`run_fmpc3_s16_5seed.py`:

  R0  accept_all               : 100% updates (512), zero replay, zero filtering (reuses Seed 1)
  R1  fullpass_uniform_replay  : 100% updates (512) + 50% Uniform Reservoir (M=256)
  R2  uniform_replay50         : Fixed 37.5% cap (192) + 50% Uniform Reservoir [ALREADY 5/5 DONE]
  R3a dedup_res_random_192     : Fixed 37.5% cap (192) + 50% DedupReservoirBuffer + RANDOM frames
  R3b openloop_dedup_res_192   : Fixed 37.5% cap (192) + 50% DedupReservoirBuffer + Priority s_i [ALREADY 5/5 DONE]
  R4  telemetry_only_mpc       : DedupReservoir + Priority s_i + Telemetry-Only MPC (R_rate = 0, no health models)
  R5  closedloop_mpc_v3        : Full FMPC-3 (+ 4 Online Ridge Health Predictors & R_rate braking) [ALREADY 5/5 DONE]

Only runs the 4 missing rungs (R0 Seeds 2-5, R1 Seeds 1-5, R3a Seeds 1-5, R4 Seeds 1-5) = 19 fast arms
(~65 min total on RTX 2080, < 3 MB disk, zero .pt checkpoints).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gc
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

import fmpc1_core as core
import run_fmpc1 as p12
import run_fmpc2 as f2
import run_fmpc3 as f3
import run_fmpc3_p121_5seed as p5
import run_fmpc3_s16_5seed as s16


SEEDS = (1, 2, 3, 4, 5)
NEW_ARMS = (
    "accept_all",
    "fullpass_uniform_replay",
    "dedup_res_random_192",
    "telemetry_only_mpc",
)


class TelemetryOnlyMPC(f3.DriftRateHealthMPC):
    """Exact DriftRateHealthMPC with health prediction & R_rate disabled (zero health feedback)."""

    def _load_phase2_identification(self, phase2_dir: Path) -> None:
        pass

    def _refit(self) -> None:
        pass

    def predict_delta(
        self, health: dict[str, float], telemetry: dict[str, float], a: int, r: float
    ) -> dict[str, float]:
        return {k: 0.0 for k in self.TARGETS}

    def observe_transition(
        self,
        pre_health: dict[str, float],
        telemetry: dict[str, float],
        a: int,
        r: float,
        post_health: dict[str, float],
    ) -> dict[str, float]:
        self.cum_updates_seen += int(a)
        pred = {k: 0.0 for k in self.TARGETS}
        real = {k: float(post_health[k] - pre_health[k]) for k in self.TARGETS}
        errors = {k: abs(real[k]) for k in self.TARGETS}
        return {"pred": pred, "real": real, "abs_err": errors}


def ablation_receipt_path(seed: int, arm: str) -> Path:
    root = s16.seed_root(seed)
    if seed == 1 and arm == "accept_all" and (root / "phase1" / "accept_all.json").exists():
        return root / "phase1" / "accept_all.json"
    return root / "ablation" / f"{arm}.json"


def run_ablation_arm(
    seed: int,
    arm_name: str,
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
) -> dict[str, Any]:
    out_path = ablation_receipt_path(seed, arm_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"[s16-Abl Seed {seed}] Skipping completed arm: {arm_name}", flush=True)
        return core.read_json(out_path)

    n_blocks = len(stream["blocks"])
    print(f"\n[s16-Abl Seed {seed}] Running arm: {arm_name} (tau={dedup_threshold:.4f})", flush=True)
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(initial_plant, model, opt, scaler)

    buf_naive = None
    buf_dedup = None
    mpc = None
    if arm_name == "fullpass_uniform_replay":
        buf_naive = core.StreamingFilterBuffer(
            capacity=core.BUFFER_CAPACITY, mode="uniform", seed=202604 + seed * 100
        )
        init_buf_diag = buf_naive.diagnostics()
    elif arm_name in ("dedup_res_random_192", "telemetry_only_mpc"):
        buf_dedup = f2.DedupReservoirBuffer(
            capacity=core.BUFFER_CAPACITY, dedup_threshold=dedup_threshold, seed=202604 + seed * 100
        )
        init_buf_diag = buf_dedup.diagnostics()
        if arm_name == "telemetry_only_mpc":
            mpc = TelemetryOnlyMPC(init_h, s16.PHASE2_DIR, budget_cap=budget_cap, total_blocks=n_blocks)
    else:
        init_buf_diag = {"size": 0, "embed_centered_rank": 0.0, "regime_entropy": 0.0, "regime_counts": {}}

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
    budget_rem = 512 if arm_name in ("accept_all", "fullpass_uniform_replay") else budget_cap
    t_arm0 = perf_counter()

    for blk_info in stream["blocks"]:
        k = int(blk_info["block"])
        z_ref = zref_by_block[k]
        t_dec0 = perf_counter()
        all_imgs = s16.decode_s16_block(loader, blk_info, seed)
        t_decode = perf_counter() - t_dec0

        aug_base = 500_000 + seed * 1_000_000 + k * 1000
        sel_seed = 600_000 + seed * 1_000_000 + k * 1000
        mpc_info = None
        telemetry: dict[str, float] = {"incoming_novelty": 0.0, "within_block_redundancy": 0.0, "info_density": 0.0}

        if arm_name == "accept_all":
            n_steps = len(blk_info["batches"])  # 32
            action = {"updates": n_steps, "replay": 0.0, "filter": "none", "alpha": 0.0}
            t_tr0 = perf_counter()
            losses = []
            for s_i in range(n_steps):
                step_u8 = all_imgs[s_i * core.BATCH_SIZE : (s_i + 1) * core.BATCH_SIZE]
                batch_f = step_u8.to(core.DEVICE, non_blocking=True).float().div_(255.0)
                lv, _ = core.e202a.train(model, opt, scaler, batch_f, aug_base + s_i, native=False)
                losses.append(lv)
            torch.cuda.synchronize()
            step_log = {
                "action": action, "updates": n_steps, "mean_loss": float(np.mean(losses)),
                "ingest": {"admitted": 0, "dedup_rejected": 0}, "buffer": init_buf_diag,
                "seconds_train": perf_counter() - t_tr0, "seconds_filter": 0.0,
            }

        elif arm_name == "fullpass_uniform_replay":
            assert buf_naive is not None
            n_steps = len(blk_info["batches"])  # 32
            action = {"updates": n_steps, "replay": 0.50, "filter": "uniform", "alpha": 0.5}
            sel_rng = np.random.default_rng(sel_seed)
            n_rep, n_cur = 16, 16
            perm_idx = sel_rng.permutation(len(all_imgs))[: n_steps * n_cur]
            t_tr0 = perf_counter()
            losses = []
            for s_i in range(n_steps):
                cur_u8 = all_imgs[perm_idx[s_i * n_cur : (s_i + 1) * n_cur]]
                if len(buf_naive.images) >= 8:
                    rep_u8 = buf_naive.sample_replay(n_rep)
                    assert rep_u8 is not None
                    step_u8 = torch.cat([cur_u8, rep_u8], dim=0)
                else:
                    extra = sel_rng.choice(len(all_imgs), size=core.BATCH_SIZE - len(cur_u8), replace=False)
                    step_u8 = torch.cat([cur_u8, all_imgs[extra]], dim=0)
                batch_f = step_u8.to(core.DEVICE, non_blocking=True).float().div_(255.0)
                lv, _ = core.e202a.train(model, opt, scaler, batch_f, aug_base + s_i, native=False)
                losses.append(lv)
            torch.cuda.synchronize()
            t_tr = perf_counter() - t_tr0
            t_f0 = perf_counter()
            ingest_stats = buf_naive.ingest_block(all_imgs, z_ref, int(blk_info["regime"]))
            t_flt = perf_counter() - t_f0
            step_log = {
                "action": action, "updates": n_steps, "mean_loss": float(np.mean(losses)),
                "ingest": ingest_stats, "buffer": buf_naive.diagnostics(),
                "seconds_train": t_tr, "seconds_filter": t_flt,
            }

        elif arm_name == "dedup_res_random_192":
            assert buf_dedup is not None
            action = {"updates": 12, "replay": 0.50, "filter": "dedup_reservoir_random", "alpha": 0.0}
            sel_rng = np.random.default_rng(sel_seed)
            n_rep, n_cur = 16, 16
            perm_idx = sel_rng.permutation(len(all_imgs))[: 12 * n_cur]
            t_tr0 = perf_counter()
            losses = []
            for s_i in range(12):
                cur_u8 = all_imgs[perm_idx[s_i * n_cur : (s_i + 1) * n_cur]]
                if len(buf_dedup.images) >= 8:
                    rep_u8 = buf_dedup.sample_replay(n_rep)
                    assert rep_u8 is not None
                    step_u8 = torch.cat([cur_u8, rep_u8], dim=0)
                else:
                    extra = sel_rng.choice(len(all_imgs), size=core.BATCH_SIZE - len(cur_u8), replace=False)
                    step_u8 = torch.cat([cur_u8, all_imgs[extra]], dim=0)
                batch_f = step_u8.to(core.DEVICE, non_blocking=True).float().div_(255.0)
                lv, _ = core.e202a.train(model, opt, scaler, batch_f, aug_base + s_i, native=False)
                losses.append(lv)
            torch.cuda.synchronize()
            t_tr = perf_counter() - t_tr0
            t_f0 = perf_counter()
            ingest_stats = buf_dedup.ingest_block(all_imgs, z_ref, int(blk_info["regime"]))
            t_flt = perf_counter() - t_f0
            step_log = {
                "action": action, "updates": 12, "mean_loss": float(np.mean(losses)),
                "ingest": ingest_stats, "buffer": buf_dedup.diagnostics(),
                "seconds_train": t_tr, "seconds_filter": t_flt,
            }

        elif arm_name == "telemetry_only_mpc":
            assert buf_dedup is not None and mpc is not None
            scores, telemetry, t_flt = p5.score_from_cached_zref(z_ref, buf_dedup)
            action, mpc_info = mpc.plan(k, cur_h, telemetry, budget_rem, buf_size=len(buf_dedup.images))
            cum_mpc_s += mpc_info["mpc_seconds"]
            precomp = (all_imgs, z_ref, scores, telemetry, t_decode, t_flt)
            step_log = f3.execute_dedup_block_fast(
                model, opt, scaler, buf_dedup, blk_info, action,
                aug_seed_base=aug_base, select_seed=sel_seed, precomputed=precomp,
            )
            del precomp
        else:
            raise ValueError(arm_name)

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

        if mpc is not None:
            mpc.observe_transition(cur_h, telemetry, step_log["updates"], float(action["replay"]), h_now)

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
            "mpc_info": mpc_info, "health": h_now, "probes": p_now, "probes_fresh": do_probe,
        })

    del model, opt, scaler
    torch.cuda.empty_cache()

    summ = p12.summarize_phase1(rows)
    summ["total_mpc_s"] = cum_mpc_s
    summ["total_monitor_s"] = cum_monitor_s
    summ["total_wall_s"] = perf_counter() - t_arm0
    summ["tau_dedup"] = dedup_threshold
    payload = {
        "seed": seed, "arm": arm_name, "summary": summ, "rows": rows,
    }
    core.atomic_json(out_path, payload)
    e = rows[-1]
    dwell_u = sum(r["updates"] for r in rows[1:] if r["mode"] == "dwell")
    print(
        f"  [s16-Abl Seed {seed}] DONE {arm_name:<25} upd={e['cum_updates']:3d} (dwell={dwell_u:3d}) | "
        f"cR={e['health']['centered_rank']:5.1f} nb={e['health']['neighbors']:.3f} cka={e['health']['cka_drift']:.3f} rM={e['health']['regime_margin_min']:.4f} bufH={e['buffer']['regime_entropy']:.3f} | "
        f"lin={e['probes']['mean_linear']*100:5.2f}% knn={e['probes']['mean_knn']*100:5.2f}% frz={e['probes']['mean_frozen_linear']*100:5.2f}% ({summ['total_wall_s']/60:.1f}m)",
        flush=True,
    )
    return payload


def run_seed(seed: int, arms: tuple[str, ...] = NEW_ARMS) -> None:
    if all(ablation_receipt_path(seed, a).exists() for a in arms):
        print(f"[s16-Abl Seed {seed}] Requested arms already complete.", flush=True)
        return

    t_s0 = perf_counter()
    print(f"\n==================== STARTING s16 ABLATION LADDER SEED {seed} ====================", flush=True)
    stream = core.build_dwell_stream(seed=seed, smoke=False)
    with ThreadPoolExecutor(max_workers=8) as pool:
        loader = core.ImageLoader(pool, stream["image_names"])
        evaluator = core.FMPC1Evaluator(pool, stream, smoke=False)

        model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
        initial_plant = core.pack_plant(model, opt, scaler)
        init_h = evaluator.measure_health(model)
        init_p = evaluator.measure_probes(model)

        # Precompute frozen Step-0 centered z_ref ONCE across all 16 blocks (identical to run_fmpc3_s16_5seed.py)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        b0_imgs = s16.decode_s16_block(loader, stream["blocks"][0], seed)
        b0_raw = core.embed_uint8(model, b0_imgs, batch_size=32)
        ref_origin_mean = b0_raw[:128].mean(dim=0)
        b0_zref = core.center_normalize(b0_raw, ref_origin_mean)

        sim0 = b0_zref @ b0_zref.T
        sim0.fill_diagonal_(-1.0)
        p99 = float(np.percentile(sim0.amax(dim=1).numpy(), 99))
        tau_dedup = 0.5 * (p99 + 1.0)
        print(f"[s16-Abl Seed {seed}] tau_dedup = {tau_dedup:.4f}", flush=True)

        zref_by_block: list[torch.Tensor] = [b0_zref]
        del b0_imgs, b0_raw, sim0
        for blk_info in stream["blocks"][1:]:
            imgs = s16.decode_s16_block(loader, blk_info, seed)
            zref_by_block.append(core.center_normalize(core.embed_uint8(model, imgs, batch_size=32), ref_origin_mean))
            del imgs

        del model, opt, scaler
        torch.cuda.empty_cache()

        for arm in arms:
            run_ablation_arm(
                seed, arm, stream, zref_by_block, loader, evaluator,
                initial_plant, init_h, init_p, dedup_threshold=tau_dedup,
            )

        del zref_by_block, loader, evaluator, initial_plant
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[s16-Abl Seed {seed}] Complete in {(perf_counter() - t_s0)/60:.2f} min", flush=True)


def main() -> None:
    core.set_determinism()
    torch.set_num_threads(1)
    t0 = perf_counter()
    for s in SEEDS:
        run_seed(s)
    print(f"\nALL 5 s16 ABLATION LADDER SEEDS COMPLETE in {(perf_counter() - t0)/60:.2f} min ({datetime.now().isoformat(timespec='seconds')})", flush=True)


if __name__ == "__main__":
    main()
