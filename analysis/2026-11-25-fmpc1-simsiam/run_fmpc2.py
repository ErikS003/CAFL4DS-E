"""FMPC-2: Targeted Fixes for Discovery B (Dedup-Gated Reservoir) & Exact-Spend Trap (Budget-Cap MPC).

Reuses the exact Seed-1 stream, Step-0 DINO-init SimSiam plant, and Phase 2 label-free step-response
receipts from FMPC-1 so all arms are strictly apples-to-apples comparable.

Fixes implemented (100% label-free):
  1. DedupReservoirBuffer:
     - Uses frozen Step-0 centered embeddings (immune to N-C live-encoder collapse).
     - Causal near-duplicate gate: tau_dedup = 0.5 * (Block0_p99 + 1.0) (~0.868), sitting cleanly
       above natural dark-night similarity (~0.76) and below jittered dwell repeats (~0.97).
     - Unique-scene reservoir admission: near-duplicates are rejected BEFORE incrementing
       `seen_unique`, so every unique scene across regimes gets equal inclusion probability
       without global Max-Min Coreset starving tightly clustered regimes (G0 night).
  2. BudgetCapHealthMPC (H=3 receding-horizon):
     - Relaxes hard equality `sum(a_k) == 192` to a true budget cap `sum(a_k) <= 192` with an
       explicit per-update compute/drift cost, so skipping monotonous dwells genuinely saves
       updates instead of forcing back-loaded dumps onto the final blocks.
     - Focuses health rewards on the 3 Phase-3-validated controllable states
       (`centered_rank`, `neighbors`, `regime_margin_min`) plus a soft `lidar` floor.

Arms evaluated (all strictly label-free control; 5-task probes strictly a posteriori):
  1. openloop_dedup_res_192 : Fixed 12 upd/blk (B=192) + DedupReservoirBuffer + 50% replay
  2. closedloop_mpc_cap     : Budget-cap H=3 Health-Guided Macro-Filter MPC (B_mpc <= 192)
  3. uniform_dedup_matched  : Fixed-rate open-loop matched to exact B_mpc updates + DedupReservoir
  4. shuffled_mpc_cap       : Exact-histogram permutation of MPC's (a_k, r_k) schedule + DedupReservoir
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
import torch

import fmpc1_core as core
import run_fmpc1 as p12
import run_fmpc1_phase3 as p3


class DedupReservoirBuffer:
    """Label-free Unique-Scene Dedup-Gated Reservoir Buffer (capacity M=256).

    Cures BOTH FMPC-1 filter failure modes:
      - Uses frozen Step-0 centered embeddings -> immune to N-C live-encoder collapse.
      - Rejects near-duplicates (> tau_dedup) BEFORE counting `seen_unique`, then runs
        standard uniform reservoir sampling -> stops dwell flooding without starving
        tightly clustered regimes like G0 dark night.
    """

    def __init__(
        self,
        capacity: int = core.BUFFER_CAPACITY,
        dedup_threshold: float = 0.868,
        seed: int = 202604,
    ):
        self.capacity = capacity
        self.dedup_threshold = dedup_threshold
        self.rng = np.random.default_rng(seed)

        self.images: list[torch.Tensor] = []
        self.ref_embeds: list[torch.Tensor] = []
        self.regimes_diag: list[int] = []  # diagnostic only; never used by filter or MPC
        self.seen_total: int = 0
        self.seen_unique: int = 0
        self.admitted_total: int = 0
        self.dedup_rejected_total: int = 0

    def _ref_mat(self) -> torch.Tensor | None:
        if not self.ref_embeds:
            return None
        return torch.stack(self.ref_embeds, dim=0)

    def score_block(
        self, z_ref: torch.Tensor, z_live: torch.Tensor
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Compute per-frame novelty/uniqueness scores + pure label-free block telemetry."""
        sim_ref_self = z_ref @ z_ref.T
        sim_ref_self.fill_diagonal_(-1.0)
        red_ref = float(sim_ref_self.amax(dim=1).mean())

        sim_live_self = z_live @ z_live.T
        sim_live_self.fill_diagonal_(-1.0)
        red_live = float(sim_live_self.amax(dim=1).mean())

        buf_mat = self._ref_mat()
        if buf_mat is None or len(buf_mat) == 0:
            nov_dist = 1.0 - sim_ref_self.amax(dim=1).numpy()
            frac_dedup = 0.0
        else:
            max_sim = (z_ref @ buf_mat.T).amax(dim=1).numpy()
            nov_dist = 1.0 - max_sim
            frac_dedup = float((max_sim > self.dedup_threshold).mean())

        within_dist = 1.0 - sim_ref_self.amax(dim=1).numpy()
        score = 0.5 * core.midranks(nov_dist) + 0.5 * core.midranks(within_dist)

        telemetry = {
            "incoming_novelty": float(nov_dist.mean()),
            "within_block_redundancy": red_ref,
            "live_redundancy": red_live,
            "live_compression": float(red_live - red_ref),
            "frac_above_dedup": frac_dedup,
            # Effective non-duplicate information density: near 0 on dwells, high on fresh/shifts.
            "info_density": float(nov_dist.mean() * max(0.0, 1.0 - red_ref)),
        }
        return score, telemetry

    def ingest_block(self, images_u8: torch.Tensor, z_ref: torch.Tensor, regime_diag: int) -> dict[str, int]:
        """Two-stage dedup-gated unique-scene reservoir ingestion (O(M) per frame).

        Stage 1: Deduplicate incoming block against BOTH existing buffer AND already-kept frames
                 from the same arriving block (so 16 copies of the same dwell scene inside one
                 block only count as 1 unique scene!).
        Stage 2: Feed only unique scenes into standard Vitter reservoir sampling over `seen_unique`.
        """
        admitted = 0
        dedup_rej = 0
        unique_in_blk = 0

        cur_len = len(self.ref_embeds)
        buf_mat = torch.zeros((self.capacity, z_ref.shape[1]), dtype=torch.float32)
        if cur_len > 0:
            buf_mat[:cur_len] = torch.stack(self.ref_embeds, dim=0)

        # Pre-allocated matrix for unique scenes accepted from THIS block (O(1) append, zero re-stacking)
        blk_mat = torch.zeros((len(images_u8), z_ref.shape[1]), dtype=torch.float32)
        blk_len = 0

        order = self.rng.permutation(len(images_u8))
        for idx in order:
            self.seen_total += 1
            zi = z_ref[int(idx)]

            # Check near-duplicate against buffer
            is_dup = False
            if cur_len > 0:
                if float((buf_mat[:cur_len] @ zi).max()) > self.dedup_threshold:
                    is_dup = True

            # Check near-duplicate against already-seen unique frames in this block
            if not is_dup and blk_len > 0:
                if float((blk_mat[:blk_len] @ zi).max()) > self.dedup_threshold:
                    is_dup = True

            if is_dup:
                dedup_rej += 1
                continue

            # Genuine unique scene!
            blk_mat[blk_len] = zi
            blk_len += 1
            unique_in_blk += 1
            self.seen_unique += 1

            if cur_len < self.capacity:
                self.images.append(images_u8[int(idx)])
                self.ref_embeds.append(zi)
                self.regimes_diag.append(int(regime_diag))
                buf_mat[cur_len] = zi
                cur_len += 1
                admitted += 1
            else:
                j = int(self.rng.integers(0, self.seen_unique))
                if j < self.capacity:
                    self.images[j] = images_u8[int(idx)]
                    self.ref_embeds[j] = zi
                    self.regimes_diag[j] = int(regime_diag)
                    buf_mat[j] = zi
                    admitted += 1

        self.admitted_total += admitted
        self.dedup_rejected_total += dedup_rej
        return {
            "admitted": admitted,
            "dedup_rejected": dedup_rej,
            "unique_in_block": unique_in_blk,
            "seen_unique_total": self.seen_unique,
        }

    def sample_replay(self, count: int) -> torch.Tensor | None:
        if count <= 0 or len(self.images) == 0:
            return None
        replace = len(self.images) < count
        picks = self.rng.choice(len(self.images), size=count, replace=replace)
        return torch.stack([self.images[int(i)] for i in picks])

    def diagnostics(self) -> dict[str, Any]:
        n = len(self.images)
        if n < 4:
            return {"size": n, "embed_centered_rank": 0.0, "regime_entropy": 0.0, "regime_counts": {}}
        mat = torch.stack(self.ref_embeds, dim=0)
        c_rank = float(core.e202a.measurements.rankme(mat - mat.mean(0)))
        reg_vals, reg_cnts = np.unique(self.regimes_diag, return_counts=True)
        p = reg_cnts / reg_cnts.sum()
        ent = float(-(p * np.log(np.maximum(p, 1e-12))).sum())
        return {
            "size": n,
            "embed_centered_rank": c_rank,
            "regime_entropy": ent,
            "regime_counts": {str(int(k)): int(v) for k, v in zip(reg_vals, reg_cnts, strict=True)},
            "admitted_total": self.admitted_total,
            "dedup_rejected_total": self.dedup_rejected_total,
            "seen_unique": self.seen_unique,
        }


class BudgetCapHealthMPC:
    """Receding-horizon (H=3) Budget-Cap Health-Guided Macro-Filter MPC (sum a_k <= B_cap).

    Key upgrades over FMPC-1's exact-spend MPC:
      1. True budget cap (`sum a_k <= 192`) + explicit per-update compute cost -> skipping
         monotonous dwells genuinely saves gradient steps instead of dumping them on late blocks.
      2. Uses `info_density` relative to an online causal fresh-block scale (running 75th
         percentile of observed info_density, initialized at Block 0's own fresh info_density!),
         so dwell blocks (ratio ~ 0.07) cleanly select Hold (a=0) while fresh shifts select
         measured updates (8-16) proportional to their novelty and health headroom.
      3. Focuses health rewards/barriers on the 3 validated predictive states
         (`centered_rank`, `neighbors`, `regime_margin_min`) + gentle `lidar` floor.
    """

    TARGETS = ("centered_rank", "lidar", "neighbors", "regime_margin_min")
    ACTION_GRID: list[tuple[int, float]] = [
        (0, 0.0),    # Hold / save compute & protect health on dwells
        (8, 0.0),    # Low current
        (8, 0.50),   # Low + 50% dedup-reservoir replay
        (16, 0.0),   # Medium current
        (16, 0.50),  # Medium + 50% dedup-reservoir replay
        (24, 0.0),   # High current
        (24, 0.50),  # High + 50% dedup-reservoir replay
    ]

    def __init__(
        self,
        init_health: dict[str, Any],
        phase2_dir: Path,
        budget_cap: int = 192,
        total_blocks: int = 16,
        compute_cost_per_24: float = 0.72,
    ):
        self.init_h = {k: float(init_health[k]) for k in self.TARGETS}
        self.budget_cap = budget_cap
        self.total_blocks = total_blocks
        self.horizon = 3
        self.compute_cost = compute_cost_per_24

        self.scales = {
            "centered_rank": max(1.0, 0.15 * self.init_h["centered_rank"]),
            "lidar": max(1.0, 0.15 * self.init_h["lidar"]),
            "neighbors": 0.15,
            "regime_margin_min": 0.010,
        }
        self.floors = {
            "centered_rank": 0.80 * self.init_h["centered_rank"],
            "lidar": 0.75 * self.init_h["lidar"],
            "neighbors": 0.68,
            "regime_margin_min": 0.025,
        }

        self.X_hist: list[np.ndarray] = []
        self.Y_hist: dict[str, list[float]] = {k: [] for k in self.TARGETS}
        self.weights: list[float] = []
        self.models: dict[str, Ridge] = {}

        self.obs_nov: list[float] = []
        self.obs_red: list[float] = []
        self.obs_info: list[float] = []

        self._load_phase2_identification(phase2_dir)
        self._refit()

    def _featurize(self, health: dict[str, float], telemetry: dict[str, float], a: int, r: float) -> np.ndarray:
        u = float(a) / 24.0
        if u <= 0.0:
            return np.zeros(10, dtype=np.float64)
        nov = float(telemetry["incoming_novelty"])
        red = float(telemetry["within_block_redundancy"])
        c_rank_rel = float(health["centered_rank"]) / max(1.0, self.init_h["centered_rank"])
        lidar_rel = float(health["lidar"]) / max(1.0, self.init_h["lidar"])
        nbr = float(health["neighbors"])
        reg_min = float(health["regime_margin_min"]) / 0.04
        return np.array(
            [
                u,
                u * r,
                u * nov,
                u * red,
                u * r * nov,
                u * r * red,
                u * c_rank_rel,
                u * lidar_rel,
                u * nbr,
                u * reg_min,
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
        for k in self.TARGETS:
            y = np.asarray(self.Y_hist[k], dtype=np.float64)
            mdl = Ridge(alpha=1.0, fit_intercept=False)
            mdl.fit(X, y, sample_weight=w)
            self.models[k] = mdl

    def predict_delta(self, health: dict[str, float], telemetry: dict[str, float], a: int, r: float) -> dict[str, float]:
        if a <= 0:
            return {k: 0.0 for k in self.TARGETS}
        feat = self._featurize(health, telemetry, a, r).reshape(1, -1)
        return {k: float(self.models[k].predict(feat)[0]) for k in self.TARGETS}

    def observe_transition(
        self, pre_health: dict[str, float], telemetry: dict[str, float], a: int, r: float, post_health: dict[str, float]
    ) -> dict[str, float]:
        pred = self.predict_delta(pre_health, telemetry, a, r)
        real = {k: float(post_health[k] - pre_health[k]) for k in self.TARGETS}
        errors = {k: abs(pred[k] - real[k]) for k in self.TARGETS}
        if a > 0:
            self.X_hist.append(self._featurize(pre_health, telemetry, a, r))
            self.weights.append(1.5)
            for k in self.TARGETS:
                self.Y_hist[k].append(real[k])
            self._refit()
        return {"pred": pred, "real": real, "abs_err": errors}

    def _health_penalty(self, h: dict[str, float]) -> float:
        pen = 0.0
        # Primary weight on the 3 validated controllable states; light safety weight on lidar.
        weights = {"centered_rank": 1.2, "lidar": 0.35, "neighbors": 2.4, "regime_margin_min": 1.2}
        for k, w in weights.items():
            shortfall = max(0.0, (self.floors[k] - h[k]) / self.scales[k])
            pen += w * (shortfall + 2.0 * shortfall * shortfall)
        return pen

    def plan(
        self,
        block_idx: int,
        cur_health: dict[str, float],
        cur_telemetry: dict[str, float],
        budget_rem: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Solve H=3 budget-cap receding-horizon MPC (`sum a_k <= budget_cap`)."""
        t0 = perf_counter()
        self.obs_nov.append(float(cur_telemetry["incoming_novelty"]))
        self.obs_red.append(float(cur_telemetry["within_block_redundancy"]))
        self.obs_info.append(float(cur_telemetry["info_density"]))

        blocks_left = self.total_blocks - block_idx
        h_steps = min(self.horizon, blocks_left)

        # Causal reference for fresh-block information scale: 80th percentile of observed info_density
        # (equals Block 0's own fresh info_density on block 0, stays anchored to fresh scale across dwells!).
        fresh_ref_info = max(0.10, float(np.percentile(self.obs_info, 80)))

        # Causal prior for unobserved future blocks inside the H-step lookahead
        if len(self.obs_info) == 1:
            fut_telem = {
                "incoming_novelty": 0.40,
                "within_block_redundancy": 0.75,
                "info_density": 0.40 * 0.25,
            }
        else:
            fut_telem = {
                "incoming_novelty": float(np.mean(self.obs_nov)),
                "within_block_redundancy": float(np.mean(self.obs_red)),
                "info_density": float(np.mean(self.obs_info)),
            }

        best_score = -1e18
        best_plan: tuple[tuple[int, float], ...] | None = None
        best_term_h: dict[str, float] | None = None
        n_feasible = 0

        step0_grid = [(a, r) for (a, r) in self.ACTION_GRID if (block_idx > 0 or r == 0.0)]
        grids = [step0_grid] + [self.ACTION_GRID for _ in range(h_steps - 1)]

        for plan in product(*grids):
            plan_upd = sum(a for a, _ in plan)
            b_after = budget_rem - plan_upd
            # Hard budget-CAP constraint only (no forced spend!)
            if b_after < 0:
                continue
            n_feasible += 1

            h_sim = {k: float(cur_health[k]) for k in self.TARGETS}
            total_val = 0.0
            for step_j, (a, r) in enumerate(plan):
                tel = cur_telemetry if step_j == 0 else fut_telem
                delta = self.predict_delta(h_sim, tel, a, r)
                for k in self.TARGETS:
                    h_sim[k] += delta[k]

                # 1. Diminishing-returns learning value weighted by causal info_density / fresh_ref
                #    Exponent 0.65 favors well-paced 16-update fresh blocks over 24-update dumps!
                u = a / 24.0
                u_eff = u ** 0.65 if u > 0 else 0.0
                info_ratio = min(1.5, tel["info_density"] / fresh_ref_info)
                replay_synergy = 1.0 + (0.14 if (r > 0.0 and (block_idx + step_j) > 0) else 0.0)
                learn_val = 1.45 * u_eff * info_ratio * replay_synergy

                # 2. Explicit compute & plasticity cost per update (lets MPC genuinely save updates!)
                upd_cost = self.compute_cost * u

                # 3. Predicted label-free geometry preservation (neighbors + worst-regime margin)
                margin_val = 0.35 * (delta["regime_margin_min"] / self.scales["regime_margin_min"])
                nbr_val = 0.65 * (delta["neighbors"] / self.scales["neighbors"])

                # 4. Health-floor barrier penalty
                h_pen = 0.90 * self._health_penalty(h_sim)

                total_val += learn_val - upd_cost + margin_val + nbr_val - h_pen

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


def make_uniform_schedule(total_updates: int, total_blocks: int = 16, replay: float = 0.50) -> list[tuple[int, float]]:
    """Distribute `total_updates` as evenly as possible across `total_blocks`."""
    base = total_updates // total_blocks
    rem = total_updates % total_blocks
    sched: list[tuple[int, float]] = []
    for k in range(total_blocks):
        u_k = base + (1 if k < rem else 0)
        sched.append((u_k, 0.0 if k == 0 else replay))
    return sched


def run_fmpc2_arm(
    arm_name: str,
    policy_mode: str,
    stream: dict[str, Any],
    loader: core.ImageLoader,
    evaluator: core.FMPC1Evaluator,
    ref_encoder_model: torch.nn.Module,
    ref_origin_imgs: torch.Tensor,
    ref_origin_mean: torch.Tensor,
    initial_plant: dict[str, Any],
    init_h: dict[str, Any],
    init_p: dict[str, Any],
    root: Path,
    *,
    dedup_threshold: float,
    fixed_schedule: list[tuple[int, float]] | None = None,
    budget_cap: int | None = None,
    phase2_dir: Path | None = None,
    on_progress: Callable[[list[dict[str, Any]]], None] | None = None,
) -> dict[str, Any]:
    out_dir = root / "fmpc2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{arm_name}.json"
    if out_path.exists():
        print(f"[FMPC-2] Skipping completed arm: {arm_name}", flush=True)
        return core.read_json(out_path)

    started = perf_counter()
    cap = core.TOTAL_UPDATE_BUDGET if budget_cap is None else budget_cap
    print(f"\n[FMPC-2] Running arm: {arm_name} ({policy_mode}, tau_dedup={dedup_threshold:.3f})", flush=True)
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(initial_plant, model, opt, scaler)
    buf = DedupReservoirBuffer(capacity=core.BUFFER_CAPACITY, dedup_threshold=dedup_threshold, seed=202604)

    mpc = (
        BudgetCapHealthMPC(init_h, phase2_dir or root / "phase2", budget_cap=cap, total_blocks=len(stream["blocks"]))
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
    budget_rem = cap
    online_forecasts: list[dict[str, Any]] = []

    for blk_info in stream["blocks"]:
        k = int(blk_info["block"])
        precomp = p3.score_coreset_block(model, ref_encoder_model, buf, loader, blk_info, ref_origin_imgs, ref_origin_mean)
        _, _, _, telemetry, _, _ = precomp

        mpc_info = None
        if policy_mode == "mpc":
            assert mpc is not None
            action, mpc_info = mpc.plan(k, cur_h, telemetry, budget_rem)
            cum_mpc_s += mpc_info["mpc_seconds"]
        elif policy_mode == "openloop":
            action = {"updates": 12, "replay": 0.50, "filter": "dedup_reservoir", "alpha": 0.5}
        elif policy_mode == "schedule":
            assert fixed_schedule is not None
            u_k, r_k = fixed_schedule[k]
            action = {"updates": int(u_k), "replay": float(r_k), "filter": "dedup_reservoir", "alpha": 0.5}
        else:
            raise ValueError(policy_mode)

        step_log = p3.execute_coreset_block(
            model,
            ref_encoder_model,
            opt,
            scaler,
            buf,
            loader,
            blk_info,
            action,
            ref_origin_imgs,
            ref_origin_mean,
            aug_seed_base=500_000 + k * 1000,
            select_seed=600_000 + k * 1000,
            precomputed=precomp,
        )
        cum_updates += step_log["updates"]
        budget_rem -= step_log["updates"]
        cum_train_s += step_log["seconds_train"]
        cum_filter_s += step_log["seconds_filter"]

        t_m0 = perf_counter()
        h_now = evaluator.measure_health(model)
        cum_monitor_s += perf_counter() - t_m0

        fc_log = None
        if mpc is not None:
            fc_log = mpc.observe_transition(cur_h, telemetry, step_log["updates"], float(action["replay"]), h_now)
            online_forecasts.append({"block": k, "updates": step_log["updates"], "replay": action["replay"], **fc_log})

        do_probe = ((k + 1) % 2 == 0) or (k == len(stream["blocks"]) - 1)
        p_now = evaluator.measure_probes(model) if do_probe else rows[-1]["probes"]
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
            f"  blk {k:02d} (G{blk_info['regime']} {blk_info['mode']:<5}) a={step_log['updates']:2d} r={action['replay']:.2f} "
            f"(cum={cum_updates:3d}) | info={telemetry['info_density']:.3f} uniq={step_log['ingest']['unique_in_block']:4d} "
            f"bufH={step_log['buffer']['regime_entropy']:.3f} | "
            f"cRank={h_now['centered_rank']:5.2f} lidar={h_now['lidar']:5.2f} nbr={h_now['neighbors']:.3f} regMin={h_now['regime_margin_min']:.4f} | "
            f"lin={p_now['mean_linear']:.3f} knn={p_now['mean_knn']:.3f} frz={p_now['mean_frozen_linear']:.3f}",
            flush=True,
        )
        if on_progress is not None:
            on_progress(rows)

    del model, opt, scaler
    torch.cuda.empty_cache()

    summ = p12.summarize_phase1(rows)
    summ["total_mpc_s"] = cum_mpc_s
    summ["total_monitor_s"] = cum_monitor_s
    summ["total_wall_s"] = perf_counter() - started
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


def main() -> None:
    core.set_determinism()
    torch.set_num_threads(2)
    root = core.OUT_ROOT / "seed1"
    cal = core.read_json(root / "calibration.json")
    # Causal near-duplicate threshold: midpoint between Block-0 fresh p99 (0.736) and 1.0 -> 0.868!
    # Zero peeking at downstream regimes; sits cleanly above natural night similarity (~0.76) & below dwell (~0.97).
    tau_dedup = 0.5 * (float(cal["fresh_b0_nn_p99"]) + 1.0)
    print(f"[FMPC-2] Causal near-duplicate threshold tau_dedup = 0.5*(p99={cal['fresh_b0_nn_p99']:.4f} + 1.0) = {tau_dedup:.4f}", flush=True)

    stream = core.build_dwell_stream(seed=1, smoke=False)
    anchors_blob = torch.load(root / "anchors.pt", map_location="cpu", weights_only=True)
    ref_origin_imgs = anchors_blob["ref_origin_imgs"]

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
        ref_origin_mean = core.embed_uint8(ref_encoder_model, ref_origin_imgs).mean(dim=0)

        init_h = evaluator.measure_health(model)
        init_p = evaluator.measure_probes(model)
        del model, opt, scaler
        torch.cuda.empty_cache()

        # 1. Open-Loop Fixed (12/blk, B=192) + DedupReservoirBuffer + 50% replay (isolates Fix 1!)
        run_fmpc2_arm(
            "openloop_dedup_res_192",
            "openloop",
            stream,
            loader,
            evaluator,
            ref_encoder_model,
            ref_origin_imgs,
            ref_origin_mean,
            initial_plant,
            init_h,
            init_p,
            root,
            dedup_threshold=tau_dedup,
        )

        # 2. Closed-Loop Budget-Cap H=3 Health-Guided Macro-Filter MPC (Fix 1 + Fix 2!)
        mpc_res = run_fmpc2_arm(
            "closedloop_mpc_cap",
            "mpc",
            stream,
            loader,
            evaluator,
            ref_encoder_model,
            ref_origin_imgs,
            ref_origin_mean,
            initial_plant,
            init_h,
            init_p,
            root,
            dedup_threshold=tau_dedup,
        )

        mpc_sched = [(int(r["action"]["updates"]), float(r["action"]["replay"])) for r in mpc_res["rows"][1:]]
        b_mpc = sum(a for a, _ in mpc_sched)
        unif_matched_sched = make_uniform_schedule(b_mpc, total_blocks=len(stream["blocks"]), replay=0.50)

        rng_shuf = np.random.default_rng(20261125)
        perm = rng_shuf.permutation(len(mpc_sched))
        shuf_sched = [mpc_sched[int(i)] for i in perm]

        print(f"\n[FMPC-2] MPC realized budget B_mpc = {b_mpc} / 192", flush=True)
        print(f"[FMPC-2] MPC schedule:             {mpc_sched}", flush=True)
        print(f"[FMPC-2] Uniform-matched schedule: {unif_matched_sched}", flush=True)
        print(f"[FMPC-2] Shuffled-MPC schedule:    {shuf_sched}", flush=True)

        # 3. Budget-Matched Uniform Open-Loop + DedupReservoirBuffer (exact B_mpc updates!)
        run_fmpc2_arm(
            "uniform_dedup_matched",
            "schedule",
            stream,
            loader,
            evaluator,
            ref_encoder_model,
            ref_origin_imgs,
            ref_origin_mean,
            initial_plant,
            init_h,
            init_p,
            root,
            dedup_threshold=tau_dedup,
            fixed_schedule=unif_matched_sched,
        )

        # 4. Exact-Histogram Shuffled-Schedule Honesty Control + DedupReservoirBuffer (exact B_mpc updates!)
        run_fmpc2_arm(
            "shuffled_mpc_cap",
            "schedule",
            stream,
            loader,
            evaluator,
            ref_encoder_model,
            ref_origin_imgs,
            ref_origin_mean,
            initial_plant,
            init_h,
            init_p,
            root,
            dedup_threshold=tau_dedup,
            fixed_schedule=shuf_sched,
        )

    print(f"\nFMPC-2 done in {(perf_counter() - t_start)/60:.2f} min ({datetime.now().isoformat(timespec='seconds')})", flush=True)


if __name__ == "__main__":
    main()
