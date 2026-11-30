"""FMPC-3: Drift-Rate Health-Guided Macro-Filter MPC (Fixes Barrier Lock-In & Double-Pass Overhead).

Grounded directly in the FMPC-1 + FMPC-2 + P1.2.1 findings:
  1. Keeps `DedupReservoirBuffer` (Fix 1: frozen Step-0 centered embeddings + causal near-duplicate
     gate `tau_dedup = 0.5*(p99 + 1.0)` before incrementing `seen_unique`), which eliminated both
     N-C live-embedding collapse and tight-regime G0 night starvation.
  2. Replaces FMPC-2's Step-0-anchored level floor (`neighbors >= 0.68`, which caused permanent
     receding-horizon freeze lock-in on both s16 and P1.2.1) with a strictly *rate-based*
     health-efficiency objective (`DriftRateHealthMPC`):
       - Penalizes predicted 1-step excess representation drift (`delta_cka_drift`, which had
         SNR=2.63 in Phase 2 and partial Spearman rho = -0.58 linear / -0.46 kNN at matched budget!).
       - Rewards predicted 1-step geometry preservation (`delta_regime_margin_min`, `delta_neighbors`,
         `delta_centered_rank`).
       - Uses a gentler, well-paced macro-action grid `a in {0, 4, 8, 12}` x `r in {0.0, 0.50}`,
         avoiding the single-regime Block-0 `a=24` shock while staying responsive across long streams.
       - Never locks in at `a=0` because all health terms act on 1-step rates rather than a fixed
         Step-0 level threshold!
  3. Engineering fix: drops the unused live-encoder scoring pass (`z_live`) and runs frozen Step-0
     `z_ref` inference in fp16 autocast, cutting filter wall-clock overhead by >4x.

Supports both streams via CLI:
  python run_fmpc3.py --stream s16     # 16-block dwell-skewed stream (seed1)
  python run_fmpc3.py --stream p121    # 55-block P1.2.1 constructed drive (p121-seed1)
  python run_fmpc3.py --dry-run        # Fast offline simulation on saved s16 & p121 telemetry
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
import torch
import torch.nn.functional as F

import fmpc1_core as core
import run_fmpc1 as p12
import run_fmpc2 as f2


def score_dedup_block_fast(
    ref_encoder_model: torch.nn.Module,
    buf: f2.DedupReservoirBuffer,
    loader: core.ImageLoader,
    block_info: dict[str, Any],
    ref_origin_mean: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, dict[str, float], float, float]:
    """Single-pass fp16 frozen-ref block scoring (eliminates redundant live-encoder pass)."""
    t0 = perf_counter()
    if not any(block_info["jittered"]):
        flat_ids = [idx for ids in block_info["batches"] for idx in ids]
        all_imgs = loader.decode_uint8(flat_ids, jitter=False, seed=0)
    else:
        decoded_batches = [
            loader.decode_uint8(ids, jitter=jit, seed=20260000 + block_info["block"] * 1000 + b_i)
            for b_i, (ids, jit) in enumerate(zip(block_info["batches"], block_info["jittered"], strict=True))
        ]
        all_imgs = torch.cat(decoded_batches, dim=0)
    t_decode = perf_counter() - t0

    t_f0 = perf_counter()
    ref_encoder_model.to(core.DEVICE)
    z_ref = core.center_normalize(core.embed_uint8(ref_encoder_model, all_imgs, batch_size=32), ref_origin_mean)
    ref_encoder_model.cpu()
    torch.cuda.empty_cache()

    # Pure frozen-ref self-similarity & buffer novelty (immune to N-C live compression)
    sim_ref_self = z_ref @ z_ref.T
    sim_ref_self.fill_diagonal_(-1.0)
    max_within = sim_ref_self.amax(dim=1)
    red_ref = float(max_within.mean())
    within_dist = 1.0 - max_within.numpy()
    # Non-duplicate yield using the exact same causal Block-0 threshold tau_dedup:
    # near 0 on true dwells (sim ~ 0.97 > 0.86), near 1 on fresh day AND fresh dark night (sim ~ 0.50-0.76 < 0.86)!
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
    t_filter = perf_counter() - t_f0
    return all_imgs, z_ref, score, telemetry, t_decode, t_filter


def execute_dedup_block_fast(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    buf: f2.DedupReservoirBuffer,
    block_info: dict[str, Any],
    action: dict[str, Any],
    *,
    aug_seed_base: int,
    select_seed: int,
    precomputed: tuple[torch.Tensor, torch.Tensor, np.ndarray, dict[str, float], float, float],
) -> dict[str, Any]:
    all_imgs, z_ref, scores, telemetry, t_decode, t_filter = precomputed
    regime_diag = int(block_info["regime"])
    n_batches = len(block_info["batches"])
    updates_req = min(int(action["updates"]), n_batches)
    replay_ratio = float(action["replay"])

    sel_rng = np.random.default_rng(select_seed)
    n_rep_per_step = int(round(core.BATCH_SIZE * replay_ratio))
    n_cur_per_step = core.BATCH_SIZE - n_rep_per_step

    losses: list[float] = []
    grad_norms: list[float] = []
    t_train = 0.0

    if updates_req > 0:
        need_cur = updates_req * max(1, n_cur_per_step)
        top_idx = np.argsort(-scores, kind="stable")[:need_cur]
        sel_rng.shuffle(top_idx)
        cur_slots = [top_idx[s * n_cur_per_step : (s + 1) * n_cur_per_step] for s in range(updates_req)]

        t_tr0 = perf_counter()
        for step_i, c_idx in enumerate(cur_slots):
            cur_u8 = all_imgs[c_idx]
            if n_rep_per_step > 0 and len(buf.images) >= 8:
                rep_u8 = buf.sample_replay(n_rep_per_step)
                assert rep_u8 is not None
                step_u8 = torch.cat([cur_u8, rep_u8], dim=0)
            else:
                if len(cur_u8) < core.BATCH_SIZE:
                    extra = sel_rng.choice(len(all_imgs), size=core.BATCH_SIZE - len(cur_u8), replace=False)
                    step_u8 = torch.cat([cur_u8, all_imgs[extra]], dim=0)
                else:
                    step_u8 = cur_u8
            batch_f = step_u8.to(core.DEVICE, non_blocking=True).float().div_(255.0)
            loss_val, gnorm = core.e202a.train(
                model, optimizer, scaler, batch_f, aug_seed_base + step_i, native=False
            )
            losses.append(loss_val)
            grad_norms.append(gnorm)
        torch.cuda.synchronize()
        t_train = perf_counter() - t_tr0

    t_ing0 = perf_counter()
    ingest_stats = buf.ingest_block(all_imgs, z_ref, regime_diag)
    t_filter += perf_counter() - t_ing0

    return {
        "block": int(block_info["block"]),
        "regime": regime_diag,
        "mode": block_info["mode"],
        "action": dict(action),
        "updates": updates_req,
        "mean_loss": float(np.mean(losses)) if losses else None,
        "mean_grad_norm": float(np.mean(grad_norms)) if grad_norms else None,
        "telemetry": telemetry,
        "ingest": ingest_stats,
        "buffer": buf.diagnostics(),
        "seconds_decode": t_decode,
        "seconds_filter": t_filter,
        "seconds_train": t_train,
    }


class DriftRateHealthMPC:
    """Receding-horizon (H=3) Drift-Rate & Geometry-Efficiency Macro-Filter MPC.

    Fixes FMPC-2's permanent freeze trap by replacing Step-0-anchored absolute level floors
    with strictly rate-based health efficiency:
      - Targets predicted: (`centered_rank`, `neighbors`, `regime_margin_min`, `cka_drift`).
        All four passed Phase 2 controllability (SNR = 4.93, 2.70, 1.60, 2.63).
      - Penalizes predicted 1-step excess representation drift (`delta_cka_drift`, partial rho = -0.58
        with downstream linear accuracy at matched budget).
      - Rewards predicted 1-step geometry preservation (`delta_regime_margin_min`, `delta_neighbors`,
        `delta_centered_rank`).
      - Gentle macro-action grid `a in {0, 4, 8, 12}` x `r in {0.0, 0.50}` eliminates the Block-0
        `a=24` shock while adapting responsively across both 16-block and 55-block streams.
      - Because all health terms act on 1-step *rates* (`delta = 0` when `a = 0`), there is NO
        receding-horizon procrastination / permanent barrier lock-in!
    """

    TARGETS = ("centered_rank", "neighbors", "regime_margin_min", "cka_drift")
    ACTION_GRID: list[tuple[int, float]] = [
        (0, 0.0),    # Hold on dwells / redundant regimes
        (4, 0.0),    # Gentle current (e.g., Block-0 warm-up before buffer fills)
        (4, 0.50),   # Gentle + 50% dedup-reservoir replay
        (8, 0.0),    # Moderate current
        (8, 0.50),   # Moderate + 50% dedup-reservoir replay
        (12, 0.0),   # Full shift current
        (12, 0.50),  # Full shift + 50% dedup-reservoir replay
    ]

    def __init__(
        self,
        init_health: dict[str, Any],
        phase2_dir: Path,
        budget_cap: int = 192,
        total_blocks: int = 16,
        compute_cost_per_12: float = 0.62,
    ):
        self.init_h = {k: float(init_health[k]) for k in self.TARGETS}
        self.budget_cap = budget_cap
        self.total_blocks = total_blocks
        self.horizon = 3
        self.compute_cost = compute_cost_per_12

        # Natural 1-block delta scales (dimensionless rate normalization)
        self.delta_scales = {
            "centered_rank": 3.0,
            "neighbors": 0.05,
            "regime_margin_min": 0.004,
            "cka_drift": 0.035,
        }

        self.X_hist: list[np.ndarray] = []
        self.Y_hist: dict[str, list[float]] = {k: [] for k in self.TARGETS}
        self.weights: list[float] = []
        self.models: dict[str, Ridge] = {}

        self.obs_nov: list[float] = []
        self.obs_red: list[float] = []
        self.obs_info: list[float] = []
        self.cum_updates_seen: int = 0

        self._load_phase2_identification(phase2_dir)
        self._refit()

    def _featurize(self, health: dict[str, float], telemetry: dict[str, float], a: int, r: float) -> np.ndarray:
        """Action-conditioned feature vector (strictly zero when a == 0)."""
        u = float(a) / 24.0  # Keep exact Phase 2 normalization scale (u = a / 24)
        if u <= 0.0:
            return np.zeros(10, dtype=np.float64)
        nov = float(telemetry["incoming_novelty"])
        red = float(telemetry["within_block_redundancy"])
        c_rank_rel = float(health["centered_rank"]) / max(1.0, self.init_h["centered_rank"])
        nbr = float(health["neighbors"])
        reg_min = float(health["regime_margin_min"]) / 0.04
        cka = float(health["cka_drift"])
        return np.array(
            [
                u,
                u * r,
                u * nov,
                u * red,
                u * r * nov,
                u * r * red,
                u * c_rank_rel,
                u * nbr,
                u * reg_min,
                u * cka,
            ],
            dtype=np.float64,
        )

    def _load_phase2_identification(self, phase2_dir: Path) -> None:
        for p in sorted(phase2_dir.glob("branch-*.json")):
            rec = core.read_json(p)
            a = int(rec["action"]["updates"])
            if a == 0:
                continue
            r = float(rec["action"]["replay"])
            feat = self._featurize(rec["pre_health"], rec["telemetry"], a, r)
            self.X_hist.append(feat)
            self.weights.append(0.5)
            for k in self.TARGETS:
                self.Y_hist[k].append(float(rec["delta_health"][k]))

    def _refit(self) -> None:
        X = np.vstack(self.X_hist)
        w = np.asarray(self.weights, dtype=np.float64)
        # Exact closed-form weighted Ridge(alpha=1.0, fit_intercept=False): (X^T W X + I) b = X^T W y
        XtW = X.T * w[None, :]
        A = XtW @ X + 1.0 * np.eye(X.shape[1], dtype=np.float64)
        for k in self.TARGETS:
            y = np.asarray(self.Y_hist[k], dtype=np.float64)
            self.models[k] = np.linalg.solve(A, XtW @ y)

    def predict_delta(self, health: dict[str, float], telemetry: dict[str, float], a: int, r: float) -> dict[str, float]:
        if a <= 0:
            return {k: 0.0 for k in self.TARGETS}
        feat = self._featurize(health, telemetry, a, r)
        return {k: float(feat @ self.models[k]) for k in self.TARGETS}

    def observe_transition(
        self, pre_health: dict[str, float], telemetry: dict[str, float], a: int, r: float, post_health: dict[str, float]
    ) -> dict[str, float]:
        pred = self.predict_delta(pre_health, telemetry, a, r)
        real = {k: float(post_health[k] - pre_health[k]) for k in self.TARGETS}
        errors = {k: abs(pred[k] - real[k]) for k in self.TARGETS}
        self.cum_updates_seen += int(a)
        if a > 0:
            self.X_hist.append(self._featurize(pre_health, telemetry, a, r))
            self.weights.append(1.5)
            for k in self.TARGETS:
                self.Y_hist[k].append(real[k])
            self._refit()
        return {"pred": pred, "real": real, "abs_err": errors}

    def plan(
        self,
        block_idx: int,
        cur_health: dict[str, float],
        cur_telemetry: dict[str, float],
        budget_rem: int,
        buf_size: int = 0,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Solve H=3 rate-based budget-cap MPC (`sum a_k <= budget_cap`)."""
        t0 = perf_counter()
        self.obs_nov.append(float(cur_telemetry["incoming_novelty"]))
        self.obs_red.append(float(cur_telemetry["within_block_redundancy"]))
        self.obs_info.append(float(cur_telemetry["info_density"]))

        blocks_left = self.total_blocks - block_idx
        h_steps = min(self.horizon, blocks_left)

        # Causal fresh-block reference scale (80th percentile of observed info_density)
        fresh_ref_info = max(0.10, float(np.percentile(self.obs_info, 80)))

        # Causal prior for unobserved future blocks inside horizon
        if len(self.obs_info) == 1:
            fut_telem = {
                "incoming_novelty": 0.42,
                "within_block_redundancy": 0.72,
                "info_density": 0.30,
            }
        else:
            fut_telem = {
                "incoming_novelty": float(np.mean(self.obs_nov)),
                "within_block_redundancy": float(np.mean(self.obs_red)),
                "info_density": float(np.mean(self.obs_info)),
            }

        # Replay readiness: on Block 0 (empty buffer), current-only has no replay protection yet,
        # so learning value is gently damped to encourage a warm-up step (a=4..8) rather than a shock!
        step0_grid = [(a, r) for (a, r) in self.ACTION_GRID if (block_idx > 0 or r == 0.0)]
        grids = [step0_grid] + [self.ACTION_GRID for _ in range(h_steps - 1)]

        best_score = -1e18
        best_plan: tuple[tuple[int, float], ...] | None = None
        best_term_h: dict[str, float] | None = None
        n_feasible = 0

        for plan in product(*grids):
            plan_upd = sum(a for a, _ in plan)
            if plan_upd > budget_rem:
                continue
            n_feasible += 1

            h_sim = {k: float(cur_health[k]) for k in self.TARGETS}
            total_val = 0.0
            for step_j, (a, r) in enumerate(plan):
                tel = cur_telemetry if step_j == 0 else fut_telem
                if a == 0:
                    continue  # Exact zero rate change and zero cost -> cannot procrastinate or lock in!

                delta = self.predict_delta(h_sim, tel, a, r)
                for k in self.TARGETS:
                    h_sim[k] += delta[k]

                u12 = a / 12.0
                # 1. Diminishing-returns novelty/information value
                u_eff = u12 ** 0.70
                info_ratio = min(1.4, tel["info_density"] / fresh_ref_info)
                # Buffer readiness factor: encourages gentler warm-up when buffer isn't populated yet,
                # and rewards replay once buffer has multi-block coverage.
                has_buf = (buf_size >= 64) if step_j == 0 else True
                if not has_buf:
                    replay_mult = 0.78
                else:
                    replay_mult = 1.15 if r > 0.0 else 0.92
                learn_val = 1.45 * u_eff * info_ratio * replay_mult

                # 2. Explicit compute cost (mildly increases once cumulative updates pass ~120
                #    so long streams naturally shift from adaptation mode into selective maintenance!)
                sat_scale = 1.0 + 0.25 * min(2.0, (self.cum_updates_seen + sum(x[0] for x in plan[:step_j])) / 160.0)
                upd_cost = self.compute_cost * sat_scale * u12

                # 3. Strictly RATE-based label-free health efficiency (grounded in partial-corr audit):
                #    - Penalize positive CKA drift rate (strongest partial predictor of downstream harm)
                #    - Reward regime_margin_min & neighbors & centered_rank rate preservation
                d_cka = max(0.0, delta["cka_drift"]) / self.delta_scales["cka_drift"]
                d_reg = delta["regime_margin_min"] / self.delta_scales["regime_margin_min"]
                d_nbr = delta["neighbors"] / self.delta_scales["neighbors"]
                d_cr = delta["centered_rank"] / self.delta_scales["centered_rank"]

                rate_val = (
                    -0.45 * (d_cka + 0.35 * d_cka * d_cka)
                    + 0.30 * d_reg
                    + 0.28 * d_nbr
                    + 0.12 * d_cr
                )

                # Slight discount over lookahead steps so current block takes precedence cleanly
                gamma = 0.90 ** step_j
                total_val += gamma * (learn_val - upd_cost + rate_val)

            if total_val > best_score:
                best_score = total_val
                best_plan = plan
                best_term_h = dict(h_sim)

        assert best_plan is not None
        a0, r0 = best_plan[0]
        dt_mpc = perf_counter() - t0
        action = {"updates": int(a0), "replay": float(r0), "filter": "dedup_reservoir", "alpha": 0.5}
        info = {
            "mpc_seconds": dt_mpc,
            "n_feasible_plans": n_feasible,
            "chosen_plan": [[int(a), float(r)] for a, r in best_plan],
            "best_score": float(best_score),
            "predicted_terminal_health": best_term_h,
            "budget_rem_before": int(budget_rem),
            "fresh_ref_info": float(fresh_ref_info),
        }
        return action, info


def run_fmpc3_arm(
    arm_name: str,
    policy_mode: str,
    stream: dict[str, Any],
    loader: core.ImageLoader,
    evaluator: core.FMPC1Evaluator,
    ref_encoder_model: torch.nn.Module,
    ref_origin_mean: torch.Tensor,
    initial_plant: dict[str, Any],
    init_h: dict[str, Any],
    init_p: dict[str, Any],
    out_dir: Path,
    phase2_dir: Path,
    *,
    dedup_threshold: float,
    budget_cap: int,
    fixed_schedule: list[tuple[int, float]] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{arm_name}.json"
    if out_path.exists():
        print(f"[FMPC-3] Skipping completed arm: {arm_name}", flush=True)
        return core.read_json(out_path)

    n_blocks = len(stream["blocks"])
    print(f"\n[FMPC-3] Running arm: {arm_name} ({policy_mode}, blocks={n_blocks}, cap={budget_cap}, tau={dedup_threshold:.3f})", flush=True)
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(initial_plant, model, opt, scaler)
    buf = f2.DedupReservoirBuffer(capacity=core.BUFFER_CAPACITY, dedup_threshold=dedup_threshold, seed=202604)

    mpc = (
        DriftRateHealthMPC(init_h, phase2_dir, budget_cap=budget_cap, total_blocks=n_blocks)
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

    for blk_info in stream["blocks"]:
        k = int(blk_info["block"])
        precomp = score_dedup_block_fast(ref_encoder_model, buf, loader, blk_info, ref_origin_mean)
        _, _, _, telemetry, _, _ = precomp

        mpc_info = None
        if policy_mode == "mpc":
            assert mpc is not None
            action, mpc_info = mpc.plan(k, cur_h, telemetry, budget_rem, buf_size=len(buf.images))
            cum_mpc_s += mpc_info["mpc_seconds"]
        elif policy_mode == "schedule":
            assert fixed_schedule is not None
            u_k, r_k = fixed_schedule[k]
            action = {"updates": int(u_k), "replay": float(r_k), "filter": "dedup_reservoir", "alpha": 0.5}
        else:
            raise ValueError(policy_mode)

        step_log = execute_dedup_block_fast(
            model,
            opt,
            scaler,
            buf,
            blk_info,
            action,
            aug_seed_base=500_000 + k * 1000,
            select_seed=600_000 + k * 1000,
            precomputed=precomp,
        )
        del precomp
        cum_updates += step_log["updates"]
        budget_rem -= step_log["updates"]
        cum_train_s += step_log["seconds_train"]
        cum_filter_s += step_log["seconds_filter"]

        # Skip redundant GPU health evaluation on Hold blocks (weights did not change!)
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
            # Also reuse previous probe if cum_updates hasn't changed since last fresh probe!
            last_fresh = next((r for r in reversed(rows) if r.get("probes_fresh", r["block"] == 0)), rows[0])
            if cum_updates == last_fresh["cum_updates"]:
                p_now = last_fresh["probes"]
            else:
                p_now = evaluator.measure_probes(model)
        else:
            p_now = rows[-1]["probes"]
        cur_h = h_now

        row = {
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
        }
        rows.append(row)
        print(
            f"  blk {k:02d} (R{blk_info['regime']:>2} {blk_info['mode']:<5}) a={step_log['updates']:2d} r={action['replay']:.2f} "
            f"(cum={cum_updates:3d}) | info={telemetry['info_density']:.3f} bufH={step_log['buffer']['regime_entropy']:.3f} | "
            f"cR={h_now['centered_rank']:5.1f} nb={h_now['neighbors']:.3f} cka={h_now['cka_drift']:.3f} rM={h_now['regime_margin_min']:.4f} | "
            f"lin={p_now['mean_linear']:.3f} knn={p_now['mean_knn']:.3f} frz={p_now['mean_frozen_linear']:.3f}",
            flush=True,
        )

    del model, opt, scaler
    torch.cuda.empty_cache()

    summ = p12.summarize_phase1(rows)
    summ["total_mpc_s"] = cum_mpc_s
    summ["total_monitor_s"] = cum_monitor_s
    summ["tau_dedup"] = dedup_threshold
    payload = {
        "arm": arm_name,
        "policy_mode": policy_mode,
        "summary": summ,
        "online_forecasts": online_forecasts,
        "rows": rows,
    }
    core.atomic_json(out_path, payload)
    return payload


def dry_run_offline() -> None:
    """Offline sanity check of DriftRateHealthMPC on saved s16 AND p121 telemetry."""
    phase2_dir = core.OUT_ROOT / "seed1" / "phase2"
    for tag, json_path, b_cap in [
        ("s16 (16 blocks)", core.OUT_ROOT / "seed1" / "fmpc2" / "openloop_dedup_res_192.json", 192),
        ("p121 (55 blocks)", core.OUT_ROOT / "p121-seed1" / "fmpc2" / "openloop_dedup_res_660.json", 660),
    ]:
        d = core.read_json(json_path)
        init_h = d["rows"][0]["health"]
        n_blk = len(d["rows"]) - 1
        mpc = DriftRateHealthMPC(init_h, phase2_dir, budget_cap=b_cap, total_blocks=n_blk)
        print(f"\n=== OFFLINE DRY-RUN: {tag} (cap={b_cap}) ===")
        if tag.startswith("s16"):
            for k in mpc.TARGETS:
                print(f"  Ridge[{k}]: {[round(float(c), 4) for c in mpc.models[k].coef_]}")
        h = {k: float(init_h[k]) for k in mpc.TARGETS}
        b_rem = b_cap
        tot = 0
        dwell_u, fresh_u = 0, 0
        sched = []
        for row in d["rows"][1:]:
            k = row["block"] - 1
            tel = dict(row["telemetry"])
            uniq = row.get("ingest", {}).get("unique_in_block", 1024)
            non_dup = min(1.0, float(uniq) / 1024.0)
            tel["info_density"] = float(tel["incoming_novelty"]) * non_dup
            act, info = mpc.plan(k, h, tel, b_rem, buf_size=0 if k == 0 else 256)
            dl = mpc.predict_delta(h, tel, act["updates"], act["replay"])
            for m in mpc.TARGETS:
                h[m] += dl[m]
            b_rem -= act["updates"]
            tot += act["updates"]
            mpc.cum_updates_seen = tot
            if row["mode"] == "dwell":
                dwell_u += act["updates"]
            else:
                fresh_u += act["updates"]
            sched.append((k, row["regime"], row["mode"], act["updates"], act["replay"], round(tel["info_density"], 3)))
        print(f"  Total updates = {tot} / {b_cap} (dwell={dwell_u}, non-dwell={fresh_u})")
        print(f"  Pred terminal health: cR={h['centered_rank']:.1f} nb={h['neighbors']:.3f} rM={h['regime_margin_min']:.4f} cka={h['cka_drift']:.3f}")
        active_blks = [s for s in sched if s[3] > 0]
        print(f"  Active blocks ({len(active_blks)}/{n_blk}): {active_blks[:12]}" + (" ..." if len(active_blks) > 12 else ""))
        if n_blk <= 20:
            for k, reg, md, a, r, inf in sched:
                print(f"    b{k:02d} R{reg:>2} {md:<5} info={inf:.3f} -> a={a:2d} r={r:.1f}")
        else:
            # Show summary per 10-block decile on p121
            for s0 in range(0, n_blk, 10):
                chunk = sched[s0 : s0 + 10]
                us = [c[3] for c in chunk]
                rs = [c[4] for c in chunk if c[3] > 0]
                print(f"    b{s0:02d}..b{s0+len(chunk)-1:02d}: updates={us} (sum={sum(us)}, replay_frac={np.mean(rs) if rs else 0:.2f})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream", choices=["s16", "p121"], default="s16")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        dry_run_offline()
        return

    core.set_determinism()
    torch.set_num_threads(1)
    phase2_dir = core.OUT_ROOT / "seed1" / "phase2"

    if args.stream == "s16":
        root = core.OUT_ROOT / "seed1"
        cal = core.read_json(root / "calibration.json")
        tau_dedup = 0.5 * (float(cal["fresh_b0_nn_p99"]) + 1.0)
        stream = core.build_dwell_stream(seed=1, smoke=False)
        anchors_blob = torch.load(root / "anchors.pt", map_location="cpu", weights_only=True)
        ref_origin_imgs = anchors_blob["ref_origin_imgs"]
        budget_cap = core.TOTAL_UPDATE_BUDGET  # 192
        out_dir = root / "fmpc3"
    else:
        root = core.OUT_ROOT / "p121-seed1"
        design = core.read_json(root / "design.json")
        tau_dedup = float(design["tau_dedup"])
        stream = core.read_json(root / "stream.json")
        # Reconstruct exact Block-0 reference origin mean from first 128 frames of Block 0
        budget_cap = int(design["budget_cap"])  # 660
        out_dir = root / "fmpc3"
        ref_origin_imgs = None

    print(f"[FMPC-3] Stream={args.stream}, blocks={len(stream['blocks'])}, budget_cap={budget_cap}, tau_dedup={tau_dedup:.4f}", flush=True)
    t_start = perf_counter()

    with ThreadPoolExecutor(max_workers=8) as pool:
        loader = core.ImageLoader(pool, stream["image_names"])
        evaluator = core.FMPC1Evaluator(pool, stream, smoke=False)

        model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
        initial_plant = core.pack_plant(model, opt, scaler)
        ref_encoder_model = core.e202a.learner(native=False)
        ref_encoder_model.load_state_dict(initial_plant["model"])
        ref_encoder_model.eval()
        for p in ref_encoder_model.parameters():
            p.requires_grad_(False)

        if ref_origin_imgs is None:
            b0_ids = [idx for batch in stream["blocks"][0]["batches"][:4] for idx in batch][:128]
            ref_origin_imgs = loader.decode_uint8(b0_ids, jitter=False, seed=0)
        ref_origin_mean = core.embed_uint8(ref_encoder_model, ref_origin_imgs, batch_size=32).mean(dim=0)
        ref_encoder_model.cpu()
        torch.cuda.empty_cache()

        init_h = evaluator.measure_health(model)
        init_p = evaluator.measure_probes(model)
        del model, opt, scaler
        torch.cuda.empty_cache()

        # 1. Closed-Loop Drift-Rate H=3 MPC (FMPC-3)
        mpc_res = run_fmpc3_arm(
            "closedloop_mpc_v3",
            "mpc",
            stream,
            loader,
            evaluator,
            ref_encoder_model,
            ref_origin_mean,
            initial_plant,
            init_h,
            init_p,
            out_dir,
            phase2_dir,
            dedup_threshold=tau_dedup,
            budget_cap=budget_cap,
        )

        mpc_sched = [(int(r["action"]["updates"]), float(r["action"]["replay"])) for r in mpc_res["rows"][1:]]
        b_mpc = sum(a for a, _ in mpc_sched)
        unif_sched = f2.make_uniform_schedule(b_mpc, total_blocks=len(stream["blocks"]), replay=0.50)

        rng_shuf = np.random.default_rng(20261125)
        perm = rng_shuf.permutation(len(mpc_sched))
        shuf_sched = [mpc_sched[int(i)] for i in perm]

        print(f"\n[FMPC-3:{args.stream}] Realized B_mpc3 = {b_mpc} / {budget_cap}", flush=True)
        print(f"[FMPC-3:{args.stream}] MPC schedule:      {mpc_sched}", flush=True)
        print(f"[FMPC-3:{args.stream}] Uniform schedule:  {unif_sched}", flush=True)
        print(f"[FMPC-3:{args.stream}] Shuffled schedule: {shuf_sched}", flush=True)

        # 2. Budget-Matched Uniform Open-Loop + DedupReservoirBuffer
        run_fmpc3_arm(
            "uniform_dedup_v3_matched",
            "schedule",
            stream,
            loader,
            evaluator,
            ref_encoder_model,
            ref_origin_mean,
            initial_plant,
            init_h,
            init_p,
            out_dir,
            phase2_dir,
            dedup_threshold=tau_dedup,
            budget_cap=budget_cap,
            fixed_schedule=unif_sched,
        )

        # 3. Exact-Histogram Shuffled-Schedule Honesty Control
        run_fmpc3_arm(
            "shuffled_mpc_v3",
            "schedule",
            stream,
            loader,
            evaluator,
            ref_encoder_model,
            ref_origin_mean,
            initial_plant,
            init_h,
            init_p,
            out_dir,
            phase2_dir,
            dedup_threshold=tau_dedup,
            budget_cap=budget_cap,
            fixed_schedule=shuf_sched,
        )

    print(f"\nFMPC-3 ({args.stream}) done in {(perf_counter() - t_start)/60:.2f} min ({datetime.now().isoformat(timespec='seconds')})", flush=True)


if __name__ == "__main__":
    main()
