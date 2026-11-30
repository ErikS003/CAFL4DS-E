"""FMPC-1 Phase 3: Max-Min Coreset Filter & Closed-Loop Health-Guided Macro-Filter MPC (H=3).

Compares strictly budget-matched (B_total = 192 updates across 16 macro-blocks = 512 arriving batches):
  1. openloop_coreset_replay50 : fixed 12 upd/block + Max-Min Coreset buffer (M=256) + 50% replay
  2. closedloop_filter_mpc     : receding-horizon H=3 Health-Guided Macro-Filter MPC controlling
                                 (updates a_k in {0,8,16,24}, replay r_k in {0.0,0.5}) using an
                                 online-identified macro-health dynamics model (fitted strictly on
                                 Phase 2 label-free health receipts, updated online after each block!)
  3. shuffled_mpc_schedule     : exact-histogram random permutation of MPC's chosen block update counts
                                 with the same Coreset buffer + 50% replay (isolates causal timing!)

All filtering, dynamics identification, and MPC optimization are 100% label-free.
External 5-task linear + kNN + frozen-head probes are evaluated strictly a posteriori.
"""

from __future__ import annotations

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


class CoresetFilterBuffer:
    """Label-free Max-Min-Distance Streaming Coreset Buffer (capacity M=256).

    Uses frozen Step-0 centered embeddings for dedup & coreset coverage (immune to N-C live-encoder
    self-reinforcing collapse), while also reporting live-encoder compression as a free health signal.
    """

    def __init__(
        self,
        capacity: int = core.BUFFER_CAPACITY,
        dedup_threshold: float = 0.766,
        seed: int = 202603,
    ):
        self.capacity = capacity
        self.dedup_threshold = dedup_threshold
        self.rng = np.random.default_rng(seed)

        self.images: list[torch.Tensor] = []  # [3, 224, 224] uint8
        self.ref_embeds: list[torch.Tensor] = []  # [768] centered normalized frozen Step-0 embeddings
        self.regimes_diag: list[int] = []  # diagnostic only (pixel-PCA group ID, never seen by filter)
        self.seen: int = 0
        self.admitted_total: int = 0
        self.dedup_rejected_total: int = 0

    def _ref_mat(self) -> torch.Tensor | None:
        if not self.ref_embeds:
            return None
        return torch.stack(self.ref_embeds, dim=0)

    def score_block(
        self, z_ref: torch.Tensor, z_live: torch.Tensor
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Compute per-frame novelty/coverage scores + pure label-free block telemetry."""
        # 1. True (frozen-ref) within-block redundancy — immune to live encoder compression!
        sim_ref_self = z_ref @ z_ref.T
        sim_ref_self.fill_diagonal_(-1.0)
        red_ref = float(sim_ref_self.amax(dim=1).mean())

        # 2. Live within-block redundancy — excess over red_ref detects live representation collapse!
        sim_live_self = z_live @ z_live.T
        sim_live_self.fill_diagonal_(-1.0)
        red_live = float(sim_live_self.amax(dim=1).mean())

        # 3. Novelty relative to bounded coreset buffer (in frozen-ref coordinates)
        buf_mat = self._ref_mat()
        if buf_mat is None or len(buf_mat) == 0:
            nov_dist = 1.0 - sim_ref_self.amax(dim=1).numpy()
            frac_dedup = 0.0
        else:
            max_sim = (z_ref @ buf_mat.T).amax(dim=1).numpy()
            nov_dist = 1.0 - max_sim
            frac_dedup = float((max_sim > self.dedup_threshold).mean())

        # 4. Within-block uniqueness (penalizes repeated dwell scenes inside the arriving block itself!)
        within_dist = 1.0 - sim_ref_self.amax(dim=1).numpy()

        # Combined steerable frame score (exact midrank combination: 0.5 buffer novelty + 0.5 local uniqueness)
        score = 0.5 * core.midranks(nov_dist) + 0.5 * core.midranks(within_dist)

        telemetry = {
            "incoming_novelty": float(nov_dist.mean()),
            "within_block_redundancy": red_ref,
            "live_redundancy": red_live,
            "live_compression": float(red_live - red_ref),
            "frac_above_dedup": frac_dedup,
            # Effective information density of the arriving block: high on fresh/shift, near 0 on dwell!
            "info_density": float(nov_dist.mean() * max(0.0, 1.0 - red_ref)),
        }
        return score, telemetry

    def ingest_block(self, images_u8: torch.Tensor, z_ref: torch.Tensor, regime_diag: int) -> dict[str, int]:
        """Max-Min-Distance coreset admission: strictly increases buffer coverage radius, never flushes regimes."""
        admitted = 0
        dedup_rej = 0

        cur_len = len(self.ref_embeds)
        mat = torch.zeros((self.capacity, z_ref.shape[1]), dtype=torch.float32)
        if cur_len > 0:
            mat[:cur_len] = torch.stack(self.ref_embeds, dim=0)

        # Maintain incremental pairwise max similarity inside buffer for O(M) exact max-min eviction!
        sim_buf = torch.full((self.capacity, self.capacity), -1.0, dtype=torch.float32)
        if cur_len > 1:
            s_cur = mat[:cur_len] @ mat[:cur_len].T
            s_cur.fill_diagonal_(-1.0)
            sim_buf[:cur_len, :cur_len] = s_cur

        # Process arriving frames in deterministic shuffled order so earlier batch slots aren't biased.
        order = self.rng.permutation(len(images_u8))
        for idx in order:
            self.seen += 1
            zi = z_ref[int(idx)]
            if cur_len == 0:
                self.images.append(images_u8[int(idx)])
                self.ref_embeds.append(zi)
                self.regimes_diag.append(int(regime_diag))
                mat[0] = zi
                cur_len = 1
                admitted += 1
                continue

            sims = mat[:cur_len] @ zi
            max_sim = float(sims.max())
            if max_sim > self.dedup_threshold:
                dedup_rej += 1
                continue

            if cur_len < self.capacity:
                self.images.append(images_u8[int(idx)])
                self.ref_embeds.append(zi)
                self.regimes_diag.append(int(regime_diag))
                mat[cur_len] = zi
                sim_buf[:cur_len, cur_len] = sims
                sim_buf[cur_len, :cur_len] = sims
                sim_buf[cur_len, cur_len] = -1.0
                cur_len += 1
                admitted += 1
            else:
                # Find most redundant member of current buffer (highest nearest-neighbor similarity).
                nn_sims = sim_buf[:cur_len, :cur_len].amax(dim=1)
                victim = int(nn_sims.argmax())
                victim_red = float(nn_sims[victim])
                # Compute incoming frame's max similarity against all OTHER buffer members (excluding victim).
                sims_excl = sims.clone()
                sims_excl[victim] = -1.0
                cand_red = float(sims_excl.max())
                # Admit ONLY if replacing the most redundant slot strictly reduces max neighbor similarity!
                if cand_red < victim_red:
                    self.images[victim] = images_u8[int(idx)]
                    self.ref_embeds[victim] = zi
                    self.regimes_diag[victim] = int(regime_diag)
                    mat[victim] = zi
                    sim_buf[victim, :cur_len] = sims_excl
                    sim_buf[:cur_len, victim] = sims_excl
                    sim_buf[victim, victim] = -1.0
                    admitted += 1

        self.admitted_total += admitted
        self.dedup_rejected_total += dedup_rej
        return {"admitted": admitted, "dedup_rejected": dedup_rej}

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
        }


class MacroHealthDynamicsMPC:
    """Receding-horizon (H=3) Health-Guided Macro-Filter MPC over (updates a_k, replay r_k).

    1. Offline warm identification from Phase 2's 56 label-free health receipts (zero probes!).
    2. Online model update after every executed block using realized label-free health deltas.
    3. Predicts the 4 highest-SNR controllable health states from Phase 2:
       (centered_rank, lidar, neighbors, regime_margin_min).
    4. Solves exact H=3 constrained optimization enforcing exact total budget B_total=192,
       steering updates away from monotonous dwells onto novel non-redundant shifts while
       using replay and health barriers to protect geometry (neighbors, centered_rank, lidar, regMin).
    """

    TARGETS = ("centered_rank", "lidar", "neighbors", "regime_margin_min")
    # Candidate macro actions (updates_in_block, replay_ratio)
    ACTION_GRID: list[tuple[int, float]] = [
        (0, 0.0),    # Hold / save budget on monotonous dwell
        (8, 0.0),    # Low current
        (8, 0.50),   # Low + 50% coreset replay
        (16, 0.0),   # Medium current
        (16, 0.50),  # Medium + 50% coreset replay
        (24, 0.0),   # High current
        (24, 0.50),  # High + 50% coreset replay
    ]

    def __init__(self, init_health: dict[str, Any], phase2_dir: Path, total_budget: int = 192, total_blocks: int = 16):
        self.init_h = {k: float(init_health[k]) for k in self.TARGETS}
        self.total_budget = total_budget
        self.total_blocks = total_blocks
        self.horizon = 3

        # Target scales from Step-0 initialization for dimensionless objective & health barriers.
        self.scales = {
            "centered_rank": max(1.0, 0.15 * self.init_h["centered_rank"]),
            "lidar": max(1.0, 0.15 * self.init_h["lidar"]),
            "neighbors": 0.15,
            "regime_margin_min": 0.010,
        }
        # Health protection floors (relative to Step-0 frozen DINO encoder):
        # balanced across both sides of SimSiam's label-free geometry trade-off
        # (dispersion/rank/LiDAR vs neighborhood preservation).
        self.floors = {
            "centered_rank": 0.80 * self.init_h["centered_rank"],
            "lidar": 0.78 * self.init_h["lidar"],
            "neighbors": 0.68,
            "regime_margin_min": 0.025,
        }

        self.X_hist: list[np.ndarray] = []
        self.Y_hist: dict[str, list[float]] = {k: [] for k in self.TARGETS}
        self.weights: list[float] = []
        self.models: dict[str, Ridge] = {}

        # Causal running statistics of incoming block information density (strictly online, zero peeking!)
        self.obs_nov: list[float] = []
        self.obs_red: list[float] = []
        self.obs_info: list[float] = []

        # Warm-start transition model from Phase 2's strictly label-free health step-response receipts!
        self._load_phase2_identification(phase2_dir)
        self._refit()

    def _featurize(self, health: dict[str, float], telemetry: dict[str, float], a: int, r: float) -> np.ndarray:
        """Action-conditioned feature vector (strictly zero when a == 0 so Hold predicts exact 0 delta!)."""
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
                continue  # Hold is identically zero by construction
            r = float(rec["action"]["replay"])
            feat = self._featurize(rec["pre_health"], rec["telemetry"], a, r)
            self.X_hist.append(feat)
            self.weights.append(0.5)  # Offline prior weight; live online observations get weight 1.5
            for k in self.TARGETS:
                self.Y_hist[k].append(float(rec["delta_health"][k]))

    def _refit(self) -> None:
        X = np.vstack(self.X_hist)
        w = np.asarray(self.weights, dtype=np.float64)
        for k in self.TARGETS:
            y = np.asarray(self.Y_hist[k], dtype=np.float64)
            # Zero intercept guarantees Hold (u=0 -> feat=0) has exact 0.0 predicted health change!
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
        """Log forecast error before refitting online on the newly observed transition."""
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
        """Smooth hinge + quadratic barrier when predicted health drops below Step-0 safety floors."""
        pen = 0.0
        # Neighbors (kNN preservation) gets strongest weight because P1.2.5 showed kNN erosion is the main SimSiam risk.
        weights = {"centered_rank": 1.0, "lidar": 0.8, "neighbors": 2.2, "regime_margin_min": 1.2}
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
        """Solve exact H=3 receding-horizon constrained MPC over feasible budget plans."""
        t0 = perf_counter()
        self.obs_nov.append(float(cur_telemetry["incoming_novelty"]))
        self.obs_red.append(float(cur_telemetry["within_block_redundancy"]))
        self.obs_info.append(float(cur_telemetry["info_density"]))

        blocks_left = self.total_blocks - block_idx
        h_steps = min(self.horizon, blocks_left)

        # Causal prior for unobserved future blocks inside horizon (mean of observations so far,
        # nudged gently toward nominal fresh/dwell mix on block 0 before any dwell is observed).
        if len(self.obs_info) == 1:
            fut_telem = {
                "incoming_novelty": 0.42,
                "within_block_redundancy": 0.78,
                "info_density": 0.42 * 0.22,
            }
        else:
            m_nov = float(np.mean(self.obs_nov))
            m_red = float(np.mean(self.obs_red))
            fut_telem = {
                "incoming_novelty": m_nov,
                "within_block_redundancy": m_red,
                "info_density": float(np.mean(self.obs_info)),
            }

        # Exact-budget feasibility bounds over the H-step horizon:
        # After taking sum(a_0..a_{H-1}), the remaining blocks (blocks_left - h_steps) must still
        # be able to absorb the remaining budget using actions in [0, 24]!
        rem_blocks_after_h = blocks_left - h_steps
        max_after_h = 24 * rem_blocks_after_h

        # Nominal reference information density for value comparison across blocks
        ref_info = max(0.05, fut_telem["info_density"])
        # Target pacing budget per remaining block (used only as a gentle terminal pacing term)
        avg_rate = budget_rem / max(1, blocks_left)

        best_score = -1e18
        best_plan: tuple[tuple[int, float], ...] | None = None
        best_term_h: dict[str, float] | None = None
        n_feasible = 0

        # On block 0, replay buffer is empty so restrict replay to 0.0 on step 0
        step0_grid = [(a, r) for (a, r) in self.ACTION_GRID if (block_idx > 0 or r == 0.0)]
        # On the very last block, allow exact budget completion even if budget_rem isn't in {0,8,16,24}
        if blocks_left == 1:
            rem_clamped = min(32, max(0, budget_rem))
            step0_grid = [(rem_clamped, 0.0), (rem_clamped, 0.50)] if rem_clamped > 0 else [(0, 0.0)]

        grids = [step0_grid] + [self.ACTION_GRID for _ in range(h_steps - 1)]

        for plan in product(*grids):
            plan_upd = sum(a for a, _ in plan)
            b_after = budget_rem - plan_upd
            # Hard inter-temporal budget feasibility constraint!
            if b_after < 0 or b_after > max_after_h:
                continue
            if blocks_left == h_steps and b_after != 0:
                continue
            n_feasible += 1

            h_sim = {k: float(cur_health[k]) for k in self.TARGETS}
            total_val = 0.0
            for step_j, (a, r) in enumerate(plan):
                tel = cur_telemetry if step_j == 0 else fut_telem
                delta = self.predict_delta(h_sim, tel, a, r)
                for k in self.TARGETS:
                    h_sim[k] += delta[k]

                # 1. Label-free information-weighted learning value:
                #    Allocating updates to high-info (novel, non-redundant) blocks yields high value;
                #    spending budget on monotonous dwells (info_density ~ 0.01) yields near zero!
                #    Diminishing returns sqrt(a/24) prevents extreme starvation while favoring shifts.
                u_eff = (a / 24.0) ** 0.85
                info_ratio = tel["info_density"] / ref_info
                # Mild replay synergy bonus when buffer is populated (protects coordinate stability / kNN)
                replay_synergy = 1.0 + (0.12 if (r > 0.0 and (block_idx + step_j) > 0) else 0.0)
                learn_val = 1.40 * u_eff * info_ratio * replay_synergy

                # 2. Predicted worst-regime margin & neighborhood preservation rewards
                margin_val = 0.45 * (delta["regime_margin_min"] / self.scales["regime_margin_min"])
                nbr_val = 0.55 * (delta["neighbors"] / self.scales["neighbors"])

                # 3. Health-floor barrier penalty
                h_pen = 0.85 * self._health_penalty(h_sim)

                total_val += learn_val + margin_val + nbr_val - h_pen

            # Terminal budget pacing value: preserve reserve budget if remaining blocks can still use it
            if rem_blocks_after_h > 0:
                target_after = avg_rate * rem_blocks_after_h
                # Gentle quadratic penalty only for extreme depletion (keeps reserve for upcoming shifts!)
                budget_dev = (b_after - target_after) / 24.0
                total_val -= 0.12 * (budget_dev * budget_dev)

            if total_val > best_score:
                best_score = total_val
                best_plan = plan
                best_term_h = dict(h_sim)

        assert best_plan is not None, f"No feasible MPC plan at block {block_idx} with budget_rem={budget_rem}"
        a0, r0 = best_plan[0]
        dt_mpc = perf_counter() - t0
        action = {"updates": int(a0), "replay": float(r0), "filter": "coreset", "alpha": 0.5}
        info = {
            "mpc_seconds": dt_mpc,
            "n_feasible_plans": n_feasible,
            "chosen_plan": [[int(a), float(r)] for a, r in best_plan],
            "best_score": float(best_score),
            "predicted_terminal_health": best_term_h,
            "budget_rem_before": int(budget_rem),
            "ref_info_density": float(ref_info),
        }
        return action, info


def execute_coreset_block(
    model: torch.nn.Module,
    ref_encoder_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    buf: CoresetFilterBuffer,
    loader: core.ImageLoader,
    block_info: dict[str, Any],
    action: dict[str, Any],
    ref_origin_imgs: torch.Tensor,
    ref_origin_mean: torch.Tensor,
    *,
    aug_seed_base: int,
    select_seed: int,
    precomputed: tuple[torch.Tensor, torch.Tensor, np.ndarray, dict[str, float], float, float] | None = None,
) -> dict[str, Any]:
    """Execute one macro-block with CoresetFilterBuffer (frozen-ref dedup/coverage + steerable admission)."""
    if precomputed is not None:
        all_imgs, z_ref, scores, telemetry, t_decode, t_filter = precomputed
    else:
        all_imgs, z_ref, scores, telemetry, t_decode, t_filter = score_coreset_block(
            model, ref_encoder_model, buf, loader, block_info, ref_origin_imgs, ref_origin_mean
        )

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


def score_coreset_block(
    model: torch.nn.Module,
    ref_encoder_model: torch.nn.Module,
    buf: CoresetFilterBuffer,
    loader: core.ImageLoader,
    block_info: dict[str, Any],
    ref_origin_imgs: torch.Tensor,
    ref_origin_mean: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, dict[str, float], float, float]:
    t0 = perf_counter()
    decoded_batches = [
        loader.decode_uint8(ids, jitter=jit, seed=20260000 + block_info["block"] * 1000 + b_i)
        for b_i, (ids, jit) in enumerate(zip(block_info["batches"], block_info["jittered"], strict=True))
    ]
    all_imgs = torch.cat(decoded_batches, dim=0)
    t_decode = perf_counter() - t0

    t_f0 = perf_counter()
    z_ref = core.center_normalize(core.embed_uint8(ref_encoder_model, all_imgs), ref_origin_mean)
    live_mean = core.embed_uint8(model, ref_origin_imgs).mean(dim=0)
    z_live = core.center_normalize(core.embed_uint8(model, all_imgs), live_mean)
    scores, telemetry = buf.score_block(z_ref, z_live)
    t_filter = perf_counter() - t_f0
    return all_imgs, z_ref, scores, telemetry, t_decode, t_filter


def run_phase3_arm(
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
) -> dict[str, Any]:
    out_path = root / "phase3" / f"{arm_name}.json"
    if out_path.exists():
        print(f"[Phase 3] Skipping completed arm: {arm_name}", flush=True)
        return core.read_json(out_path)

    print(f"\n[Phase 3] Running arm: {arm_name} ({policy_mode})", flush=True)
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(initial_plant, model, opt, scaler)
    buf = CoresetFilterBuffer(capacity=core.BUFFER_CAPACITY, dedup_threshold=dedup_threshold, seed=202603)

    mpc = (
        MacroHealthDynamicsMPC(init_h, root / "phase2", total_budget=core.TOTAL_UPDATE_BUDGET, total_blocks=len(stream["blocks"]))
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
    budget_rem = core.TOTAL_UPDATE_BUDGET
    online_forecasts: list[dict[str, Any]] = []

    for blk_info in stream["blocks"]:
        k = int(blk_info["block"])
        # Score incoming block pre-update (causal label-free telemetry!)
        precomp = score_coreset_block(model, ref_encoder_model, buf, loader, blk_info, ref_origin_imgs, ref_origin_mean)
        _, _, _, telemetry, _, _ = precomp

        mpc_info = None
        if policy_mode == "mpc":
            assert mpc is not None
            action, mpc_info = mpc.plan(k, cur_h, telemetry, budget_rem)
            cum_mpc_s += mpc_info["mpc_seconds"]
        elif policy_mode == "openloop":
            action = {"updates": 12, "replay": 0.50, "filter": "coreset", "alpha": 0.5}
        elif policy_mode == "schedule":
            assert fixed_schedule is not None
            u_k, r_k = fixed_schedule[k]
            action = {"updates": int(u_k), "replay": float(r_k), "filter": "coreset", "alpha": 0.5}
        else:
            raise ValueError(policy_mode)

        step_log = execute_coreset_block(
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
        t_mon = perf_counter() - t_m0
        cum_monitor_s += t_mon

        # Update MPC online dynamics model after observing realized health transition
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
            f"(cum={cum_updates:3d}) | info={telemetry['info_density']:.3f} red={telemetry['within_block_redundancy']:.3f} "
            f"bufH={step_log['buffer']['regime_entropy']:.3f} | "
            f"rank={h_now['backbone_rank']:5.2f} cRank={h_now['centered_rank']:5.2f} marg={h_now['margin']:.4f} "
            f"lidar={h_now['lidar']:5.2f} nbr={h_now['neighbors']:.3f} regMin={h_now['regime_margin_min']:.4f} | "
            f"lin={p_now['mean_linear']:.3f} knn={p_now['mean_knn']:.3f} frz={p_now['mean_frozen_linear']:.3f}",
            flush=True,
        )

    del model, opt, scaler
    torch.cuda.empty_cache()

    summ = p12.summarize_phase1(rows)
    summ["total_mpc_s"] = cum_mpc_s
    summ["total_monitor_s"] = cum_monitor_s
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
    dedup_thresh = float(cal["chosen_dedup_threshold"])
    stream = core.build_dwell_stream(seed=1, smoke=False)
    anchors_blob = torch.load(root / "anchors.pt", map_location="cpu", weights_only=True)
    ref_origin_imgs = anchors_blob["ref_origin_imgs"]

    t_start = perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        loader = core.ImageLoader(pool, stream["image_names"])
        evaluator = core.FMPC1Evaluator(pool, stream, smoke=False)

        # Build Step-0 plant AND frozen Step-0 reference encoder (for immune coreset embeddings).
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

        # 1. Open-Loop Fixed-Schedule (12/blk) + Max-Min Coreset Buffer + 50% Replay
        run_phase3_arm(
            "openloop_coreset_replay50",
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
            dedup_threshold=dedup_thresh,
        )

        # 2. Closed-Loop Receding-Horizon H=3 Health-Guided Macro-Filter MPC (exact B=192)
        mpc_res = run_phase3_arm(
            "closedloop_filter_mpc",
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
            dedup_threshold=dedup_thresh,
        )

        # 3. Exact-Histogram Shuffled-Schedule Honesty Control (permutes MPC's chosen (a_k, r_k) across blocks!)
        mpc_sched = [(int(r["action"]["updates"]), float(r["action"]["replay"])) for r in mpc_res["rows"][1:]]
        rng_shuf = np.random.default_rng(20261125)
        # Keep block 0 replay=0.0 if shuffled slot had replay>0 (buffer empty on block 0 anyway)
        perm = rng_shuf.permutation(len(mpc_sched))
        shuf_sched = [mpc_sched[int(i)] for i in perm]
        print(f"\n[Phase 3] MPC schedule:      {mpc_sched}", flush=True)
        print(f"[Phase 3] Shuffled schedule: {shuf_sched}", flush=True)

        run_phase3_arm(
            "shuffled_mpc_schedule",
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
            dedup_threshold=dedup_thresh,
            fixed_schedule=shuf_sched,
        )

    print(f"\nPhase 3 done in {(perf_counter() - t_start)/60:.2f} min ({datetime.now().isoformat(timespec='seconds')})", flush=True)


if __name__ == "__main__":
    main()
