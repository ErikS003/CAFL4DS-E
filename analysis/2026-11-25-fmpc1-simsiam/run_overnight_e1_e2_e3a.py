"""Overnight Tesla T4 Experiment Queue: E1 (Compute Pareto) -> E2 (Replay Sweep & Bias Removal)
-> E3a (Branched Counterfactual System ID up to a=32) -> E1 Seeds 2-3 Expansion.

Reference controller: H=1, decay=0.90, CKA + Centered RankMe (`w_cka=0.45, q_cka=0.35, w_cr=0.25`).
All runs save atomically with skip-if-exists under `results/overnight_e123/` (< 20 MB total, zero .pt saved).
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
import run_h1_3metric_5seed as h1
import run_h1_cka_crank_5seed as cc


OUT_BASE = core.OUT_ROOT / "overnight_e123"


class ConfigurableCkaCrankMPC(cc.DriftRateH1CkaCrankMPC):
    """Reference H=1 CKA+cRank controller with configurable compute_cost, health toggle (R4 vs R5),
    and E2b replay reward modes (`current`, `equal`, `exposure`)."""

    def __init__(
        self,
        init_health: dict[str, Any],
        phase2_dir: Path,
        *,
        use_health: bool = True,
        compute_cost_per_12: float = 0.62,
        replay_reward_mode: str = "current",  # "current" (1.15/0.92), "equal" (1.0/1.0), "exposure" (1.0 vs 1-r)
        budget_cap: int = 660,
        total_blocks: int = 55,
        decay: float = 0.90,
        w_cka: float = 0.45,
        q_cka: float = 0.35,
        w_cr: float = 0.25,
    ):
        self.use_health = bool(use_health)
        self.replay_reward_mode = str(replay_reward_mode)
        super().__init__(
            init_health,
            phase2_dir,
            budget_cap=budget_cap,
            total_blocks=total_blocks,
            compute_cost_per_12=compute_cost_per_12,
            decay=decay,
            w_cka=w_cka,
            q_cka=q_cka,
            w_cr=w_cr,
        )

    def predict_delta(self, health: dict[str, float], telemetry: dict[str, float], a: int, r: float) -> dict[str, float]:
        if not self.use_health:
            return {k: 0.0 for k in self.TARGETS}
        return super().predict_delta(health, telemetry, a, r)

    def observe_transition(
        self, pre_health: dict[str, float], telemetry: dict[str, float], a: int, r: float, post_health: dict[str, float]
    ) -> dict[str, float]:
        if not self.use_health:
            self.cum_updates_seen += int(a)
            real = {k: float(post_health[k] - pre_health[k]) for k in self.TARGETS}
            return {"pred": {k: 0.0 for k in self.TARGETS}, "real": real, "abs_err": {k: abs(v) for k, v in real.items()}}
        return super().observe_transition(pre_health, telemetry, a, r, post_health)

    def plan(
        self,
        block_idx: int,
        cur_health: dict[str, float],
        cur_telemetry: dict[str, float],
        budget_rem: int,
        buf_size: int = 0,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        t0 = perf_counter()
        self.obs_nov.append(float(cur_telemetry["incoming_novelty"]))
        self.obs_red.append(float(cur_telemetry["within_block_redundancy"]))
        self.obs_info.append(float(cur_telemetry["info_density"]))

        fresh_ref_info = max(0.10, float(np.percentile(self.obs_info, 80)))
        step0_grid = [(a, r) for (a, r) in self.ACTION_GRID if (block_idx > 0 or r == 0.0)]

        best_score = -1e18
        best_act: tuple[int, float] | None = None
        best_term_h: dict[str, float] | None = None
        n_feasible = 0

        for a, r in step0_grid:
            if a > budget_rem:
                continue
            n_feasible += 1
            h_sim = {k: float(cur_health[k]) for k in self.TARGETS}
            if a == 0:
                score = 0.0
            else:
                delta = self.predict_delta(h_sim, cur_telemetry, a, r)
                for k in self.TARGETS:
                    h_sim[k] += delta[k]

                u12 = a / 12.0
                u_eff = u12 ** 0.70
                info_ratio = min(1.4, cur_telemetry["info_density"] / fresh_ref_info)
                if self.replay_reward_mode == "current":
                    replay_mult = 0.78 if buf_size < 64 else (1.15 if r > 0.0 else 0.92)
                elif self.replay_reward_mode == "equal":
                    replay_mult = 1.00
                elif self.replay_reward_mode == "exposure":
                    # Proportional to current-data exposure: (1 - r)^0.70 or linear (1 - r)
                    # Wait: linear (1 - r) matches exact fraction of new incoming images per batch!
                    replay_mult = max(0.10, 1.0 - r)
                else:
                    raise ValueError(self.replay_reward_mode)

                learn_val = 1.45 * u_eff * info_ratio * replay_mult
                sat_scale = 1.0 + 0.25 * min(2.0, self.cum_updates_seen / 160.0)
                upd_cost = self.compute_cost * sat_scale * u12

                if self.use_health:
                    d_cka = max(0.0, delta["cka_drift"]) / self.delta_scales["cka_drift"]
                    d_cr = delta["centered_rank"] / self.delta_scales["centered_rank"]
                    rate_val = -self.w_cka * (d_cka + self.q_cka * d_cka * d_cka) + self.w_cr * d_cr
                else:
                    rate_val = 0.0

                score = learn_val - upd_cost + rate_val

            if score > best_score:
                best_score = score
                best_act = (a, r)
                best_term_h = dict(h_sim)

        assert best_act is not None
        a0, r0 = best_act
        dt_mpc = perf_counter() - t0
        action = {"updates": int(a0), "replay": float(r0), "filter": "dedup_reservoir", "alpha": 0.5}
        info = {
            "mpc_seconds": dt_mpc,
            "n_feasible_plans": n_feasible,
            "chosen_plan": [[int(a0), float(r0)]],
            "best_score": float(best_score),
            "predicted_terminal_health": best_term_h,
            "budget_rem_before": int(budget_rem),
            "fresh_ref_info": float(fresh_ref_info),
        }
        return action, info


def execute_custom_block(
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    buf_dedup: f2.DedupReservoirBuffer | None,
    buf_naive: core.StreamingFilterBuffer | None,
    blk_info: dict[str, Any],
    all_imgs: torch.Tensor,
    z_ref: torch.Tensor,
    scores: np.ndarray | None,
    *,
    n_steps: int,
    replay_ratio: float,
    aug_seed_base: int,
    select_seed: int,
    use_priority: bool,
) -> dict[str, Any]:
    """Execute one block supporting arbitrary replay_ratio in [0.0, 1.0] (including 100% replay-only!)."""
    sel_rng = np.random.default_rng(select_seed)
    active_buf = buf_dedup if buf_dedup is not None else buf_naive
    assert active_buf is not None

    n_rep_per_step = int(round(core.BATCH_SIZE * replay_ratio))
    n_cur_per_step = core.BATCH_SIZE - n_rep_per_step
    actual_steps = min(int(n_steps), len(blk_info["batches"]))
    # Strict replay-only (r == 1.0): if buffer has < 8 historical images (Block 0), skip training and ingest first!
    if replay_ratio >= 0.999 and len(active_buf.images) < 8:
        actual_steps = 0

    losses: list[float] = []
    t_train = 0.0
    if actual_steps > 0:
        cur_slots: list[np.ndarray] = []
        if n_cur_per_step > 0:
            need_cur = actual_steps * n_cur_per_step
            if use_priority and scores is not None:
                top_idx = np.argsort(-scores, kind="stable")[: min(need_cur, len(all_imgs))]
                sel_rng.shuffle(top_idx)
            else:
                top_idx = sel_rng.permutation(len(all_imgs))[: min(need_cur, len(all_imgs))]
            for s_i in range(actual_steps):
                sl = top_idx[s_i * n_cur_per_step : (s_i + 1) * n_cur_per_step]
                if len(sl) < n_cur_per_step:
                    pad = sel_rng.choice(len(all_imgs), size=n_cur_per_step - len(sl), replace=False)
                    sl = np.concatenate([sl, pad])
                cur_slots.append(sl)

        t_tr0 = perf_counter()
        for step_i in range(actual_steps):
            parts = []
            if n_cur_per_step > 0:
                parts.append(all_imgs[cur_slots[step_i]])
            if n_rep_per_step > 0:
                if len(active_buf.images) >= 8:
                    rep_u8 = active_buf.sample_replay(n_rep_per_step)
                    assert rep_u8 is not None
                    parts.append(rep_u8)
                else:
                    extra = sel_rng.choice(len(all_imgs), size=n_rep_per_step, replace=False)
                    parts.append(all_imgs[extra])
            step_u8 = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            batch_f = step_u8.to(core.DEVICE, non_blocking=True).float().div_(255.0)
            lv, _ = core.e202a.train(model, opt, scaler, batch_f, aug_seed_base + step_i, native=False)
            losses.append(lv)
        torch.cuda.synchronize()
        t_train = perf_counter() - t_tr0

    t_ing0 = perf_counter()
    ingest_stats = active_buf.ingest_block(all_imgs, z_ref, int(blk_info["regime"]))
    t_ing = perf_counter() - t_ing0
    return {
        "updates": actual_steps,
        "mean_loss": float(np.mean(losses)) if losses else None,
        "ingest": ingest_stats,
        "buffer": active_buf.diagnostics(),
        "seconds_train": t_train,
        "seconds_ingest": t_ing,
    }


def run_arm_full(
    *,
    out_path: Path,
    stream_tag: str,
    seed: int,
    arm_name: str,
    kind: str,  # "R2_fixed", "R3b_fixed", "E2a_replay", "R4_mpc", "R5_mpc"
    stream: dict[str, Any],
    zref_by_block: list[torch.Tensor],
    loader: core.ImageLoader,
    evaluator: core.FMPC1Evaluator,
    initial_plant: dict[str, Any],
    init_h: dict[str, Any],
    init_p: dict[str, Any],
    init_ft: dict[str, float],
    tau_dedup: float,
    budget_cap: int,
    probe_every: int,
    fixed_updates: int = 12,
    fixed_replay: float = 0.50,
    cost_mult: float = 1.0,
    replay_reward_mode: str = "current",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"[{stream_tag} s{seed}] Skipping completed: {arm_name}", flush=True)
        return

    t0 = perf_counter()
    n_blocks = len(stream["blocks"])
    print(f"\n[{stream_tag} s{seed}] Running {arm_name} ({kind}, cost_x={cost_mult}, rep_mode={replay_reward_mode})", flush=True)

    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(initial_plant, model, opt, scaler)

    if stream_tag == "P121" and seed == 1:
        buf_seed, seed_mult = 202604, 0
    else:
        buf_seed, seed_mult = 202604 + seed * 100, seed * 1_000_000

    buf_naive = core.StreamingFilterBuffer(capacity=core.BUFFER_CAPACITY, mode="uniform", seed=buf_seed) if kind == "R2_fixed" else None
    buf_dedup = f2.DedupReservoirBuffer(capacity=core.BUFFER_CAPACITY, dedup_threshold=tau_dedup, seed=buf_seed) if kind != "R2_fixed" else None

    mpc = None
    if kind in ("R4_mpc", "R5_mpc"):
        mpc = ConfigurableCkaCrankMPC(
            init_h,
            s16.PHASE2_DIR,
            use_health=(kind == "R5_mpc"),
            compute_cost_per_12=0.62 * cost_mult,
            replay_reward_mode=replay_reward_mode,
            budget_cap=budget_cap,
            total_blocks=n_blocks,
            decay=0.90,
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
    cum_train_s = cum_filter_s = cum_mpc_s = cum_monitor_s = 0.0
    budget_rem = budget_cap
    online_forecasts: list[dict[str, Any]] = []

    for blk_info in stream["blocks"]:
        k = int(blk_info["block"])
        z_ref = zref_by_block[k]
        if stream_tag == "s16":
            all_imgs = s16.decode_s16_block(loader, blk_info, seed)
        else:
            flat_ids = [idx for ids in blk_info["batches"] for idx in ids]
            all_imgs = loader.decode_uint8(flat_ids, jitter=False, seed=0)

        scores = None
        telemetry = {"incoming_novelty": 0.0, "within_block_redundancy": 0.0, "info_density": 0.0}
        t_score = 0.0
        if buf_dedup is not None:
            scores, telemetry, t_score = p5.score_from_cached_zref(z_ref, buf_dedup)

        mpc_info = None
        if mpc is not None:
            action, mpc_info = mpc.plan(k, cur_h, telemetry, budget_rem, buf_size=len(buf_dedup.images))  # type: ignore[union-attr]
            cum_mpc_s += mpc_info["mpc_seconds"]
            u_req, r_req = int(action["updates"]), float(action["replay"])
        else:
            u_req, r_req = int(fixed_updates), float(fixed_replay)
            action = {"updates": u_req, "replay": r_req, "filter": kind}

        step_log = execute_custom_block(
            model, opt, scaler, buf_dedup, buf_naive, blk_info, all_imgs, z_ref, scores,
            n_steps=u_req, replay_ratio=r_req,
            aug_seed_base=500_000 + seed_mult + k * 1000,
            select_seed=600_000 + seed_mult + k * 1000,
            use_priority=(kind != "R2_fixed"),
        )
        del all_imgs
        if (k + 1) % 10 == 0:
            gc.collect()

        cum_updates += step_log["updates"]
        budget_rem -= step_log["updates"]
        cum_train_s += step_log["seconds_train"]
        cum_filter_s += t_score + step_log["seconds_ingest"]

        # Measure health on active blocks (only needed for R5_mpc online; also measure on endpoint + every probe_every for diagnostics)
        do_probe = ((k + 1) % probe_every == 0) or (k == n_blocks - 1)
        need_health = (kind == "R5_mpc" and step_log["updates"] > 0) or do_probe or (k == n_blocks - 1)
        if need_health and step_log["updates"] > 0:
            t_m0 = perf_counter()
            h_now = evaluator.measure_health(model)
            cum_monitor_s += perf_counter() - t_m0
        else:
            h_now = cur_h

        fc_log = None
        if mpc is not None:
            fc_log = mpc.observe_transition(cur_h, telemetry, step_log["updates"], r_req, h_now)
            online_forecasts.append({"block": k, "updates": step_log["updates"], "replay": r_req, **fc_log})

        if do_probe:
            last_fresh = next((r for r in reversed(rows) if r.get("probes_fresh", r["block"] == 0)), rows[0])
            p_now = last_fresh["probes"] if cum_updates == last_fresh["cum_updates"] else evaluator.measure_probes(model)
        else:
            p_now = rows[-1]["probes"]
        cur_h = h_now

        rows.append({
            "block": k + 1, "regime": blk_info["regime"], "mode": blk_info["mode"],
            "action": {"updates": step_log["updates"], "replay": r_req}, "updates": step_log["updates"],
            "cum_updates": cum_updates, "budget_rem": budget_rem,
            "cum_train_s": cum_train_s, "cum_filter_s": cum_filter_s, "cum_mpc_s": cum_mpc_s, "cum_monitor_s": cum_monitor_s,
            "mean_loss": step_log["mean_loss"], "telemetry": telemetry, "buffer": step_log["buffer"],
            "mpc_info": mpc_info, "forecast": fc_log, "health": h_now, "probes": p_now, "probes_fresh": do_probe,
        })

    # Free optimizer & buffer before endpoint FT20
    del opt, scaler, buf_naive, buf_dedup
    gc.collect()
    torch.cuda.empty_cache()

    end_ft = h1.measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000 + seed * 100)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    summ = p12.summarize_phase1(rows)
    summ["total_mpc_s"] = cum_mpc_s
    summ["total_monitor_s"] = cum_monitor_s
    summ["mean_finetune20"] = end_ft["mean_finetune20"]
    summ["total_wall_s"] = perf_counter() - t0
    core.atomic_json(out_path, {
        "stream": stream_tag, "seed": seed, "arm": arm_name, "kind": kind,
        "cost_mult": cost_mult, "fixed_updates": fixed_updates, "fixed_replay": fixed_replay,
        "replay_reward_mode": replay_reward_mode,
        "summary": summ, "init_finetune20": init_ft, "endpoint_finetune20": end_ft,
        "online_forecasts": online_forecasts, "rows": rows,
    })
    e = rows[-1]
    ft0, ft1 = init_ft["mean_finetune20"] * 100.0, end_ft["mean_finetune20"] * 100.0
    print(
        f"  [{stream_tag} s{seed}] DONE {arm_name:<28} upd={e['cum_updates']:4d} | "
        f"cR={e['health']['centered_rank']:5.1f} cka={e['health']['cka_drift']:.3f} | "
        f"Lin={e['probes']['mean_linear']*100:5.2f}% kNN={e['probes']['mean_knn']*100:5.2f}% Frz={e['probes']['mean_frozen_linear']*100:5.2f}% | "
        f"FT20={ft1:5.2f}% ({ft1-ft0:+.2f}pp) ({summ['total_wall_s']/60:.1f}m)",
        flush=True,
    )


def run_e3a_branched_id(
    stream_tag: str,
    seed: int,
    stream: dict[str, Any],
    zref_by_block: list[torch.Tensor],
    loader: core.ImageLoader,
    evaluator: core.FMPC1Evaluator,
    initial_plant: dict[str, Any],
    tau_dedup: float,
    fork_blocks: list[int],
    ft20_fork_blocks: set[int],
) -> None:
    """E3a: Branched counterfactual system identification across a in {0, 4, 8, 12, 16, 24, 32}
    from identical parent checkpoints along a reference 8-upd/blk 50%-replay trajectory."""
    out_dir = OUT_BASE / "e3a_branches" / f"{stream_tag}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    actions_u = (0, 4, 8, 12, 16, 24, 32)
    expected = [out_dir / f"blk{b:02d}_a{a:02d}.json" for b in fork_blocks for a in actions_u]
    if all(p.exists() for p in expected):
        print(f"[E3a {stream_tag} s{seed}] All {len(expected)} branches complete — skipping.", flush=True)
        return

    print(f"\n==================== E3a BRANCHED ID: {stream_tag} SEED {seed} (forks={fork_blocks}) ====================", flush=True)
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(initial_plant, model, opt, scaler)
    buf_seed, seed_mult = (202604, 0) if (stream_tag == "P121" and seed == 1) else (202604 + seed * 100, seed * 1_000_000)
    buf = f2.DedupReservoirBuffer(capacity=core.BUFFER_CAPACITY, dedup_threshold=tau_dedup, seed=buf_seed)

    max_fork = max(fork_blocks)
    for blk_info in stream["blocks"]:
        k = int(blk_info["block"])
        if k > max_fork:
            break
        z_ref = zref_by_block[k]
        if stream_tag == "s16":
            all_imgs = s16.decode_s16_block(loader, blk_info, seed)
        else:
            flat_ids = [idx for ids in blk_info["batches"] for idx in ids]
            all_imgs = loader.decode_uint8(flat_ids, jitter=False, seed=0)
        scores, telemetry, _ = p5.score_from_cached_zref(z_ref, buf)

        if k in fork_blocks:
            need_this = [a for a in actions_u if not (out_dir / f"blk{k:02d}_a{a:02d}.json").exists()]
            if need_this:
                pre_h = evaluator.measure_health(model)
                pre_p = evaluator.measure_probes(model)
                do_ft = k in ft20_fork_blocks
                pre_ft = h1.measure_endpoint_finetune(model, evaluator, steps=20, seed=950_000 + k * 10) if do_ft else None
                parent_plant = core.pack_plant(model, opt, scaler)
                parent_buf_state = (list(buf.images), list(buf.ref_embeds), list(buf.regimes_diag), buf.seen_total, buf.seen_unique)

                for a in need_this:
                    t_b0 = perf_counter()
                    core.restore_plant(parent_plant, model, opt, scaler)
                    # Clone buffer state without mutating parent
                    b_clone = f2.DedupReservoirBuffer(capacity=core.BUFFER_CAPACITY, dedup_threshold=tau_dedup, seed=buf_seed + 999)
                    b_clone.images = list(parent_buf_state[0])
                    b_clone.ref_embeds = list(parent_buf_state[1])
                    b_clone.regimes_diag = list(parent_buf_state[2])
                    b_clone.seen_total = parent_buf_state[3]
                    b_clone.seen_unique = parent_buf_state[4]

                    r_use = 0.0 if (k == 0 or len(b_clone.images) < 8) else 0.50
                    step_log = execute_custom_block(
                        model, opt, scaler, b_clone, None, blk_info, all_imgs, z_ref, scores,
                        n_steps=a, replay_ratio=r_use,
                        aug_seed_base=700_000 + seed_mult + k * 1000,
                        select_seed=800_000 + seed_mult + k * 1000,
                        use_priority=True,
                    )
                    post_h = pre_h if a == 0 else evaluator.measure_health(model)
                    post_p = pre_p if a == 0 else evaluator.measure_probes(model)
                    post_ft = (pre_ft if a == 0 else h1.measure_endpoint_finetune(model, evaluator, steps=20, seed=950_000 + k * 10)) if do_ft else None
                    delta_h = {mk: float(post_h[mk] - pre_h[mk]) for mk in pre_h if isinstance(pre_h[mk], (int, float))}
                    delta_ft = (float(post_ft["mean_finetune20"] - pre_ft["mean_finetune20"]) * 100.0) if (pre_ft and post_ft) else None
                    core.atomic_json(out_dir / f"blk{k:02d}_a{a:02d}.json", {
                        "stream": stream_tag, "seed": seed, "block": k, "regime": blk_info["regime"], "mode": blk_info["mode"],
                        "action": {"updates": a, "replay": r_use},
                        "telemetry": telemetry, "pre_health": pre_h, "post_health": post_h, "delta_health": delta_h,
                        "pre_probes": pre_p, "post_probes": post_p,
                        "pre_ft20": pre_ft["mean_finetune20"] * 100.0 if pre_ft else None,
                        "post_ft20": post_ft["mean_finetune20"] * 100.0 if post_ft else None,
                        "delta_ft20_pp": delta_ft,
                        "train_s": step_log["seconds_train"], "wall_s": perf_counter() - t_b0,
                    })
                    del b_clone
                core.restore_plant(parent_plant, model, opt, scaler)
                del parent_plant, parent_buf_state
                gc.collect()
                torch.cuda.empty_cache()
                print(f"  [E3a {stream_tag} s{seed}] Finished all 7 branches at blk {k:02d} (mode={blk_info['mode']}, ft20={do_ft})", flush=True)

        # Advance parent along steady 8-upd/blk 50%-replay trajectory (4 upd on blk 0)
        parent_u = 4 if k == 0 else 8
        parent_r = 0.0 if k == 0 else 0.50
        execute_custom_block(
            model, opt, scaler, buf, None, blk_info, all_imgs, z_ref, scores,
            n_steps=parent_u, replay_ratio=parent_r,
            aug_seed_base=500_000 + seed_mult + k * 1000,
            select_seed=600_000 + seed_mult + k * 1000,
            use_priority=True,
        )
        del all_imgs

    del model, opt, scaler, buf
    gc.collect()
    torch.cuda.empty_cache()


def load_seed_bundle(pool: ThreadPoolExecutor, stream_tag: str, seed: int):
    if stream_tag == "s16":
        stream = core.build_dwell_stream(seed=seed, smoke=False)
        loader = core.ImageLoader(pool, stream["image_names"], cache_limit=2048)
    else:
        design, stream = p5.build_p121_stream_for_seed(pool, seed)
        loader = core.ImageLoader(pool, stream["image_names"], cache_limit=1024)

    evaluator = core.FMPC1Evaluator(pool, stream, smoke=False)
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    initial_plant = core.pack_plant(model, opt, scaler)
    init_h = evaluator.measure_health(model)
    init_p = evaluator.measure_probes(model)
    init_ft = h1.measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000 + seed * 100)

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
        budget_cap = 192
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
        budget_cap = int(design["budget_cap"])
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
    return stream, zref_by_block, loader, evaluator, initial_plant, init_h, init_p, init_ft, tau_dedup, budget_cap


def main() -> None:
    core.set_determinism()
    torch.set_num_threads(1)
    t_all = perf_counter()

    # ==================== STAGE 1A + STAGE 2 + STAGE 3A: P1.2.1 SEED 1 (shared z_ref!) ====================
    with ThreadPoolExecutor(max_workers=4) as pool:
        bundle = load_seed_bundle(pool, "P121", 1)
        stream, zref, loader, ev, plant, init_h, init_p, init_ft, tau, bcap = bundle
        common = dict(stream_tag="P121", seed=1, stream=stream, zref_by_block=zref, loader=loader,
                      evaluator=ev, initial_plant=plant, init_h=init_h, init_p=init_p, init_ft=init_ft,
                      tau_dedup=tau, budget_cap=bcap, probe_every=5)

        # E1: Fixed R2 & R3b sweeps {2, 4, 8, 12} + R4 & R5 (CKA+cRank) cost sweeps {0.75, 1.0, 1.25, 1.5, 2.0}
        e1_dir = OUT_BASE / "e1_p121_s1"
        for u in (2, 4, 8, 12):
            run_arm_full(out_path=e1_dir / f"r2_u{u}.json", arm_name=f"r2_u{u}", kind="R2_fixed", fixed_updates=u, **common)
        for u in (2, 4, 8, 12):
            run_arm_full(out_path=e1_dir / f"r3b_u{u}.json", arm_name=f"r3b_u{u}", kind="R3b_fixed", fixed_updates=u, **common)
        for cm in (0.75, 1.0, 1.25, 1.5, 2.0):
            tag = f"{cm:.2f}".replace(".", "p")
            run_arm_full(out_path=e1_dir / f"r4_c{tag}.json", arm_name=f"r4_c{tag}", kind="R4_mpc", cost_mult=cm, **common)
            run_arm_full(out_path=e1_dir / f"r5_c{tag}.json", arm_name=f"r5_c{tag}", kind="R5_mpc", cost_mult=cm, **common)

        # E2a: Fixed replay sweep at 8 upd/blk: r in {0.00, 0.25, 0.50, 0.75, 1.00}
        e2_dir = OUT_BASE / "e2_p121_s1"
        for rep in (0.0, 0.25, 0.50, 0.75, 1.00):
            rtag = int(round(rep * 100))
            run_arm_full(out_path=e2_dir / f"e2a_r{rtag:03d}.json", arm_name=f"e2a_r{rtag:03d}",
                         kind="E2a_replay", fixed_updates=8, fixed_replay=rep, **common)

        # E2b: Remove replay preference from reward (Arm B = equal, Arm C = exposure 1-r; Arm A = e1 r4_c1p00 / r5_c1p00)
        for rmode in ("equal", "exposure"):
            run_arm_full(out_path=e2_dir / f"e2b_r4_{rmode}.json", arm_name=f"e2b_r4_{rmode}",
                         kind="R4_mpc", cost_mult=1.0, replay_reward_mode=rmode, **common)
            run_arm_full(out_path=e2_dir / f"e2b_r5_{rmode}.json", arm_name=f"e2b_r5_{rmode}",
                         kind="R5_mpc", cost_mult=1.0, replay_reward_mode=rmode, **common)

        # E3a on P1.2.1 Seed 1: 8 representative checkpoints spanning early/mid/late & era shifts
        run_e3a_branched_id(
            "P121", 1, stream, zref, loader, ev, plant, tau,
            fork_blocks=[0, 4, 10, 18, 28, 36, 44, 52],
            ft20_fork_blocks={0, 10, 28, 44},
        )
        del stream, zref, loader, ev, plant
        gc.collect()
        torch.cuda.empty_cache()

    # ==================== STAGE 1B + STAGE 3B: s16 SEED 1 (shared z_ref!) ====================
    with ThreadPoolExecutor(max_workers=4) as pool:
        bundle = load_seed_bundle(pool, "s16", 1)
        stream, zref, loader, ev, plant, init_h, init_p, init_ft, tau, bcap = bundle
        common = dict(stream_tag="s16", seed=1, stream=stream, zref_by_block=zref, loader=loader,
                      evaluator=ev, initial_plant=plant, init_h=init_h, init_p=init_p, init_ft=init_ft,
                      tau_dedup=tau, budget_cap=bcap, probe_every=2)
        e1_s16 = OUT_BASE / "e1_s16_s1"
        for u in (2, 4, 8, 12):
            run_arm_full(out_path=e1_s16 / f"r2_u{u}.json", arm_name=f"r2_u{u}", kind="R2_fixed", fixed_updates=u, **common)
            run_arm_full(out_path=e1_s16 / f"r3b_u{u}.json", arm_name=f"r3b_u{u}", kind="R3b_fixed", fixed_updates=u, **common)
        for cm in (0.50, 0.75, 1.0, 1.5, 2.0):
            tag = f"{cm:.2f}".replace(".", "p")
            run_arm_full(out_path=e1_s16 / f"r4_c{tag}.json", arm_name=f"r4_c{tag}", kind="R4_mpc", cost_mult=cm, **common)
            run_arm_full(out_path=e1_s16 / f"r5_c{tag}.json", arm_name=f"r5_c{tag}", kind="R5_mpc", cost_mult=cm, **common)

        # E3a on s16 Seed 1: 6 checkpoints covering Block 0, early dwell, night shift, late dwell, overcast shift, late night
        run_e3a_branched_id(
            "s16", 1, stream, zref, loader, ev, plant, tau,
            fork_blocks=[0, 2, 4, 8, 12, 14],
            ft20_fork_blocks={2, 4, 12},
        )
        del stream, zref, loader, ev, plant
        gc.collect()
        torch.cuda.empty_cache()

    # ==================== STAGE 4 (3-SEED EXPANSION): E1 ON P1.2.1 SEEDS 2 & 3 ====================
    for sd in (2, 3):
        with ThreadPoolExecutor(max_workers=4) as pool:
            bundle = load_seed_bundle(pool, "P121", sd)
            stream, zref, loader, ev, plant, init_h, init_p, init_ft, tau, bcap = bundle
            common = dict(stream_tag="P121", seed=sd, stream=stream, zref_by_block=zref, loader=loader,
                          evaluator=ev, initial_plant=plant, init_h=init_h, init_p=init_p, init_ft=init_ft,
                          tau_dedup=tau, budget_cap=bcap, probe_every=5)
            e1_sd = OUT_BASE / f"e1_p121_s{sd}"
            for u in (4, 8):
                run_arm_full(out_path=e1_sd / f"r2_u{u}.json", arm_name=f"r2_u{u}", kind="R2_fixed", fixed_updates=u, **common)
                run_arm_full(out_path=e1_sd / f"r3b_u{u}.json", arm_name=f"r3b_u{u}", kind="R3b_fixed", fixed_updates=u, **common)
            for cm in (0.75, 1.25, 1.5, 2.0):
                tag = f"{cm:.2f}".replace(".", "p")
                run_arm_full(out_path=e1_sd / f"r4_c{tag}.json", arm_name=f"r4_c{tag}", kind="R4_mpc", cost_mult=cm, **common)
                run_arm_full(out_path=e1_sd / f"r5_c{tag}.json", arm_name=f"r5_c{tag}", kind="R5_mpc", cost_mult=cm, **common)
            del stream, zref, loader, ev, plant
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\nOVERNIGHT E1+E2+E3a+E1(s2-3) QUEUE COMPLETE in {(perf_counter()-t_all)/60:.1f} min ({datetime.now().isoformat(timespec='seconds')})", flush=True)


if __name__ == "__main__":
    main()
