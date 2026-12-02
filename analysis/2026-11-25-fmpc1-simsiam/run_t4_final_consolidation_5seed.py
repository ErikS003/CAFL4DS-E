"""Final 5-Seed Consolidation Suite on Tesla T4 (Core + Matched-Compute, Strictly Disjoint Ridge Calibration).

Final Consolidated Model (`R5-Final`):
  - Action Space: Uncapped Wide {0, 4, 8, 12, 16, 24, 32} (no hard global cap; no a=2)
  - Replay: Fixed r = 0.50 post-Block 0 (r = 0.0 on Block 0), DedupReservoirBuffer (cap 256)
  - Reference Encoder (z_ref): Exact same frozen ViT-B/16 (224px, fp16) subsampled to M = 128 frames/blk (8x faster!)
  - Objective: Clean compute cost c = 0.60, H = 1, 2-metric health rate CKA Drift + Centered RankMe (w_cka=0.45, q_cka=0.35, w_cr=0.25)
  - Dynamics Predictor: Live 5-dim linear-in-u weighted Ridge regression (`decay = 0.90`), warm-started from
    24 strictly balanced counterfactual transitions (4 checkpoints x 6 actions a in {4,8,12,16,24,32}) built
    exclusively from 3,200 BDD100K 100k/train images verified 0.0% disjoint from ALL s16 (Seeds 1-5),
    ALL P1.2.1 (Seeds 1-5), ALL regime banks, and ALL AuditBank/Probe/FT20 (100k/val) images.

Stages (all atomic skip-if-exists JSONs under `results/t4_final_5seed/`, zero .pt saved):
  - Stage 0 (~12m): Strictly Disjoint Calibration Prior (24 balanced transitions across a in {4,8,12,16,24,32})
  - Stage 1 (~50m): s16 Seeds 1-5 — R5-Final (c=0.60) + R4-Matched (c=0.60) [10 runs]
  - Stage 2 (~4.0h): P1.2.1 Seeds 1-5 — R5-Final (c=0.60) + R4-Matched (c=0.60) + R4-ComputeMatched (c=0.90)
                     + R2_u8 & R3b_u8 on Seeds 4-5 (completing 5/5 alongside E1 Seeds 1-3) [19 runs]
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gc
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

import fmpc1_core as core
import run_fmpc1 as p12
import run_fmpc2 as f2
import run_fmpc3_p121_5seed as p5
import run_fmpc3_s16_5seed as s16
import run_h1_3metric_5seed as h1
import run_overnight_e1_e2_e3a as ov


OUT_BASE = core.OUT_ROOT / "t4_final_5seed"
CAL_DIR = OUT_BASE / "disjoint_cal"
WIDE_ACTIONS: tuple[int, ...] = (0, 4, 8, 12, 16, 24, 32)
ACTIVE_CAL_ACTIONS: tuple[int, ...] = (4, 8, 12, 16, 24, 32)
SUBSAMPLE_M = 128
UNCAPPED_BUDGET = 999_999
SEEDS = (1, 2, 3, 4, 5)


class FinalConsolidatedMPC:
    """Clean, non-overcomplex H=1 CKA+cRank controller (or R4 feedforward control) with:
      - 5-dim linear-in-u feature map: [u, u*nov, u*red, u*(cRank/cRank0), u*CKA], u = a/24
      - Closed-form weighted Ridge (`alpha=1.0`, `fit_intercept=False`, `decay=0.90`)
      - Strictly disjoint 24-branch balanced warm-start prior
      - Fixed r = 0.50 post-Block 0, uncapped wide action space {0, 4, 8, 12, 16, 24, 32}, clean cost `c`
    """

    TARGETS = ("centered_rank", "cka_drift")

    def __init__(
        self,
        init_health: dict[str, Any],
        cal_dir: Path,
        *,
        use_health: bool = True,
        compute_cost: float = 0.60,
        action_updates: tuple[int, ...] = WIDE_ACTIONS,
        decay: float = 0.90,
        w_cka: float = 0.45,
        q_cka: float = 0.35,
        w_cr: float = 0.25,
        ridge_alpha: float = 1.0,
    ):
        self.init_h = {k: float(init_health[k]) for k in self.TARGETS}
        self.use_health = bool(use_health)
        self.compute_cost = float(compute_cost)
        self.action_updates = tuple(int(a) for a in action_updates)
        self.decay = float(decay)
        self.w_cka = float(w_cka)
        self.q_cka = float(q_cka)
        self.w_cr = float(w_cr)
        self.ridge_alpha = float(ridge_alpha)

        self.delta_scales = {"centered_rank": 3.0, "cka_drift": 0.035}
        self.X_hist: list[np.ndarray] = []
        self.Y_hist: dict[str, list[float]] = {k: [] for k in self.TARGETS}
        self.weights: list[float] = []
        self.models: dict[str, np.ndarray] = {}

        self.obs_info: list[float] = []
        self.cum_updates_seen: int = 0

        if self.use_health:
            self._load_disjoint_calibration(cal_dir)
            self._refit()

    def _featurize(self, health: dict[str, float], telemetry: dict[str, float], a: int) -> np.ndarray:
        u = float(a) / 24.0
        if u <= 0.0:
            return np.zeros(5, dtype=np.float64)
        nov = float(telemetry["incoming_novelty"])
        red = float(telemetry["within_block_redundancy"])
        c_rel = float(health["centered_rank"]) / max(1.0, self.init_h["centered_rank"])
        cka = float(health["cka_drift"])
        return np.array([u, u * nov, u * red, u * c_rel, u * cka], dtype=np.float64)

    def _load_disjoint_calibration(self, cal_dir: Path) -> None:
        files = sorted(cal_dir.glob("cal_blk*_a*.json"))
        if len(files) < 12:
            raise FileNotFoundError(f"Expected >=12 disjoint calibration branches in {cal_dir}, found {len(files)}")
        for p in files:
            rec = core.read_json(p)
            a = int(rec["action"]["updates"])
            if a <= 0:
                continue
            self.X_hist.append(self._featurize(rec["pre_health"], rec["telemetry"], a))
            self.weights.append(0.5)
            for k in self.TARGETS:
                self.Y_hist[k].append(float(rec["delta_health"][k]))

    def _refit(self) -> None:
        X = np.vstack(self.X_hist)
        w = np.asarray(self.weights, dtype=np.float64)
        XtW = X.T * w[None, :]
        A = XtW @ X + self.ridge_alpha * np.eye(X.shape[1], dtype=np.float64)
        for k in self.TARGETS:
            y = np.asarray(self.Y_hist[k], dtype=np.float64)
            self.models[k] = np.linalg.solve(A, XtW @ y)

    def predict_delta(self, health: dict[str, float], telemetry: dict[str, float], a: int) -> dict[str, float]:
        if (not self.use_health) or a <= 0:
            return {k: 0.0 for k in self.TARGETS}
        feat = self._featurize(health, telemetry, a)
        return {k: float(feat @ self.models[k]) for k in self.TARGETS}

    def observe_transition(
        self, pre_health: dict[str, float], telemetry: dict[str, float], a: int, post_health: dict[str, float]
    ) -> dict[str, Any]:
        # Strictly one-step-ahead online prediction BEFORE refitting on this block's realized outcome!
        pred = self.predict_delta(pre_health, telemetry, a)
        real = {k: float(post_health[k] - pre_health[k]) for k in self.TARGETS}
        abs_err = {k: abs(pred[k] - real[k]) for k in self.TARGETS}
        sq_err = {k: (pred[k] - real[k]) ** 2 for k in self.TARGETS}
        self.cum_updates_seen += int(a)
        if self.use_health and a > 0:
            self.weights = [self.decay * w for w in self.weights]
            self.X_hist.append(self._featurize(pre_health, telemetry, a))
            self.weights.append(1.5)
            for k in self.TARGETS:
                self.Y_hist[k].append(real[k])
            self._refit()
        return {"pred": pred, "real": real, "abs_err": abs_err, "sq_err": sq_err}

    def plan(
        self,
        block_idx: int,
        cur_health: dict[str, float],
        cur_telemetry: dict[str, float],
        buf_size: int = 0,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        t0 = perf_counter()
        self.obs_info.append(float(cur_telemetry["info_density"]))
        fresh_ref_info = max(0.10, float(np.percentile(self.obs_info, 80)))
        r_active = 0.0 if block_idx == 0 else 0.50

        best_score = -1e18
        best_a = 0
        best_term_h: dict[str, float] = {k: float(cur_health[k]) for k in self.TARGETS}

        for a in self.action_updates:
            r = 0.0 if a == 0 else r_active
            h_sim = {k: float(cur_health[k]) for k in self.TARGETS}
            if a == 0:
                score = 0.0
            else:
                delta = self.predict_delta(h_sim, cur_telemetry, a)
                for k in self.TARGETS:
                    h_sim[k] += delta[k]

                u12 = a / 12.0
                u_eff = u12 ** 0.70
                info_ratio = min(1.4, cur_telemetry["info_density"] / fresh_ref_info)
                replay_mult = 0.78 if buf_size < 64 else 1.15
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
                best_a = a
                best_term_h = dict(h_sim)

        r0 = 0.0 if best_a == 0 else r_active
        dt_mpc = perf_counter() - t0
        action = {"updates": int(best_a), "replay": float(r0), "filter": "dedup_reservoir", "alpha": 0.5}
        info = {
            "mpc_seconds": dt_mpc,
            "chosen_plan": [[int(best_a), float(r0)]],
            "best_score": float(best_score),
            "predicted_terminal_health": best_term_h,
            "fresh_ref_info": float(fresh_ref_info),
        }
        return action, info


def execute_subsampled_block(
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    buf_dedup: f2.DedupReservoirBuffer | None,
    buf_naive: core.StreamingFilterBuffer | None,
    n_batches_avail: int,
    all_imgs: torch.Tensor,
    sub_idx: np.ndarray | None,
    z_sub: torch.Tensor | None,
    scores_sub: np.ndarray | None,
    regime_id: int,
    *,
    n_steps: int,
    replay_ratio: float,
    aug_seed_base: int,
    select_seed: int,
    use_priority: bool,
    priority_candidates: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    sel_rng = np.random.default_rng(select_seed)
    active_buf = buf_dedup if buf_dedup is not None else buf_naive
    assert active_buf is not None

    n_rep_per_step = int(round(core.BATCH_SIZE * replay_ratio))
    n_cur_per_step = core.BATCH_SIZE - n_rep_per_step
    actual_steps = min(int(n_steps), int(n_batches_avail))
    candidate_idx, candidate_scores = priority_candidates if priority_candidates is not None else (sub_idx, scores_sub)

    losses: list[float] = []
    t_train = 0.0
    if actual_steps > 0:
        cur_slots: list[np.ndarray] = []
        if n_cur_per_step > 0:
            need_cur = actual_steps * n_cur_per_step
            if use_priority and candidate_idx is not None and candidate_scores is not None:
                ranked_sub = candidate_idx[np.argsort(-candidate_scores, kind="stable")]
                if need_cur <= len(ranked_sub):
                    chosen = ranked_sub[:need_cur].copy()
                else:
                    in_sub = np.zeros(len(all_imgs), dtype=bool)
                    in_sub[candidate_idx] = True
                    rest = np.flatnonzero(~in_sub)
                    extra_n = min(need_cur - len(ranked_sub), len(rest))
                    extra = sel_rng.choice(rest, size=extra_n, replace=False) if extra_n > 0 else np.array([], dtype=np.int64)
                    chosen = np.concatenate([ranked_sub, extra])
                sel_rng.shuffle(chosen)
            else:
                chosen = sel_rng.permutation(len(all_imgs))[: min(need_cur, len(all_imgs))]
            for s_i in range(actual_steps):
                sl = chosen[s_i * n_cur_per_step : (s_i + 1) * n_cur_per_step]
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
    if buf_dedup is not None:
        assert sub_idx is not None and z_sub is not None
        ingest_stats = buf_dedup.ingest_block(all_imgs[sub_idx], z_sub, int(regime_id))
    else:
        dummy_z = torch.zeros((len(all_imgs), 1), dtype=torch.float32)
        ingest_stats = active_buf.ingest_block(all_imgs, dummy_z, int(regime_id))
    t_ing = perf_counter() - t_ing0
    return {
        "updates": actual_steps,
        "mean_loss": float(np.mean(losses)) if losses else None,
        "ingest": ingest_stats,
        "buffer": active_buf.diagnostics(),
        "seconds_train": t_train,
        "seconds_ingest": t_ing,
    }


def build_strictly_disjoint_calibration(pool: ThreadPoolExecutor) -> None:
    """Stage 0: Collect 24 strictly balanced counterfactual transitions (4 ckpts x 6 active wide actions)
    from 3,200 BDD100K 100k/train images verified 0.0% disjoint from ALL s16 (1-5) and P1.2.1 (1-5) streams."""
    CAL_DIR.mkdir(parents=True, exist_ok=True)
    expected = [CAL_DIR / f"cal_blk{b:02d}_a{a:02d}.json" for b in (1, 2, 3, 4) for a in ACTIVE_CAL_ACTIONS]
    if all(p.exists() for p in expected) and (CAL_DIR / "disjoint_manifest.json").exists():
        print(f"[Stage 0] All {len(expected)} strictly disjoint calibration branches exist — skipping.", flush=True)
        return

    print("\n==================== STAGE 0: STRICTLY DISJOINT RIDGE CALIBRATION (24 BALANCED BRANCHES) ====================", flush=True)
    train_dir = core.e202a.DATA / "images" / "100k" / "train"
    on_disk = sorted(os.listdir(train_dir))

    # Build exhaustive forbidden set across ALL 5 seeds of P1.2.1 AND ALL 5 seeds of s16 AND all regime banks
    forbidden: set[str] = set()
    for sd in SEEDS:
        _, st_p = p5.build_p121_stream_for_seed(pool, sd)
        for b in st_p["blocks"]:
            for batch in b["batches"]:
                for i in batch:
                    forbidden.add(st_p["image_names"][str(i)])
        for ids in st_p["regime_banks"].values():
            for i in ids:
                forbidden.add(st_p["image_names"][str(i)])

        st_s = core.build_dwell_stream(seed=sd, smoke=False)
        for b in st_s["blocks"]:
            for batch in b["batches"]:
                for i in batch:
                    forbidden.add(st_s["image_names"][str(i)])
        for ids in st_s["regime_banks"].values():
            for i in ids:
                forbidden.add(st_s["image_names"][str(i)])

    disjoint_pool = [n for n in on_disk if n not in forbidden]
    if len(disjoint_pool) < 3200:
        raise RuntimeError(f"Need >=3200 disjoint train images, found {len(disjoint_pool)}")

    rng = np.random.default_rng(20261128)
    chosen = rng.choice(disjoint_pool, size=3200, replace=False).tolist()
    assert len(set(chosen) & forbidden) == 0, "LEAKAGE DETECTED in disjoint calibration pool!"
    print(f"  Verified 0.0% overlap: selected 3,200 calibration images from {len(disjoint_pool)} strictly disjoint images (excluded {len(forbidden)} stream/bank images).", flush=True)

    # Construct 5-block calibration mini-stream:
    #   B0: fresh warm-up (1,024 imgs) -> advances parent with (a=8, r=0.0) to fill DedupReservoir
    #   B1: C1_dwell_early (64 imgs, jittered 32x32)
    #   B2: C2_fresh_early (1,024 imgs)
    #   B3: C3_dwell_late  (64 imgs, jittered 32x32)
    #   B4: C4_fresh_late  (1,024 imgs)
    img_names = {str(i): name for i, name in enumerate(chosen)}
    cursor = 0
    cal_blocks: list[dict[str, Any]] = []
    block_defs = [
        (0, "fresh", 1024, 0),
        (1, "dwell", 64, 1),
        (2, "fresh", 1024, 2),
        (3, "dwell", 64, 3),
        (4, "fresh", 1024, 0),
    ]
    for blk_i, mode, n_uniq, reg in block_defs:
        ids = list(range(cursor, cursor + n_uniq))
        cursor += n_uniq
        if mode == "fresh":
            batches = [ids[j : j + core.BATCH_SIZE] for j in range(0, 1024, core.BATCH_SIZE)]
            jittered = [False] * 32
        else:
            batches = [rng.choice(ids, size=core.BATCH_SIZE, replace=False).tolist() for _ in range(32)]
            jittered = [True] * 32
        cal_blocks.append({"block": blk_i, "mode": mode, "regime": reg, "batches": batches, "jittered": jittered})

    core.atomic_json(CAL_DIR / "disjoint_manifest.json", {
        "n_on_disk": len(on_disk), "n_forbidden": len(forbidden), "n_disjoint_pool": len(disjoint_pool),
        "n_selected": len(chosen), "overlap_verified": 0, "images": chosen,
    })

    # Need evaluator (uses strictly disjoint 100k/val AuditBank + s16 regime banks for health measurement only; zero training on banks)
    ref_stream = core.build_dwell_stream(seed=1, smoke=False)
    evaluator = core.FMPC1Evaluator(pool, ref_stream, smoke=False)
    loader = core.ImageLoader(pool, img_names, cache_limit=1024)

    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    ref_model, _, _ = core.build_simsiam_plant(lr=9e-5)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    sub_rng = np.random.default_rng(777_000 + SUBSAMPLE_M)

    def decode_cal_block(blk: dict[str, Any]) -> torch.Tensor:
        if not any(blk["jittered"]):
            flat = [i for b in blk["batches"] for i in b]
            return loader.decode_uint8(flat, jitter=False, seed=0)
        parts = [
            loader.decode_uint8(ids, jitter=jit, seed=40_000_000 + blk["block"] * 1000 + bi)
            for bi, (ids, jit) in enumerate(zip(blk["batches"], blk["jittered"], strict=True))
        ]
        return torch.cat(parts, dim=0)

    # Calibrate ref_origin_mean & tau_dedup causally on Block 0's M=128 subsampled frames
    b0_imgs = decode_cal_block(cal_blocks[0])
    idx0 = sub_rng.choice(len(b0_imgs), size=SUBSAMPLE_M, replace=False)
    z0_raw = core.embed_uint8(ref_model, b0_imgs[idx0], batch_size=32)
    ref_mean = z0_raw.mean(dim=0)
    z0 = core.center_normalize(z0_raw, ref_mean)
    sim0 = z0 @ z0.T
    sim0.fill_diagonal_(-1.0)
    tau_cal = 0.5 * (float(np.percentile(sim0.amax(dim=1).numpy(), 99)) + 1.0)
    buf = f2.DedupReservoirBuffer(capacity=core.BUFFER_CAPACITY, dedup_threshold=tau_cal, seed=202699)

    # Block 0 warm-up (a=8, r=0.0)
    scores0, _, _ = p5.score_from_cached_zref(z0, buf)
    execute_subsampled_block(
        model, opt, scaler, buf, None, 32, b0_imgs, idx0, z0, scores0, 0,
        n_steps=8, replay_ratio=0.0, aug_seed_base=9_000_000, select_seed=9_100_000, use_priority=True,
    )
    del b0_imgs

    # Checkpoints 1..4: branch all 6 active wide actions at fixed r=0.50!
    for blk in cal_blocks[1:]:
        k = int(blk["block"])
        all_imgs = decode_cal_block(blk)
        sub_idx = sub_rng.choice(len(all_imgs), size=SUBSAMPLE_M, replace=False)
        z_sub = core.center_normalize(core.embed_uint8(ref_model, all_imgs[sub_idx], batch_size=32), ref_mean)
        scores_sub, telemetry, _ = p5.score_from_cached_zref(z_sub, buf)

        need = [a for a in ACTIVE_CAL_ACTIONS if not (CAL_DIR / f"cal_blk{k:02d}_a{a:02d}.json").exists()]
        if need:
            pre_h = evaluator.measure_health(model)
            parent_plant = core.pack_plant(model, opt, scaler)
            parent_buf = (list(buf.images), list(buf.ref_embeds), list(buf.regimes_diag), buf.seen_total, buf.seen_unique)
            for a in need:
                core.restore_plant(parent_plant, model, opt, scaler)
                b_clone = f2.DedupReservoirBuffer(capacity=core.BUFFER_CAPACITY, dedup_threshold=tau_cal, seed=202699 + a)
                b_clone.images = list(parent_buf[0])
                b_clone.ref_embeds = list(parent_buf[1])
                b_clone.regimes_diag = list(parent_buf[2])
                b_clone.seen_total = parent_buf[3]
                b_clone.seen_unique = parent_buf[4]
                execute_subsampled_block(
                    model, opt, scaler, b_clone, None, 32, all_imgs, sub_idx, z_sub, scores_sub, int(blk["regime"]),
                    n_steps=a, replay_ratio=0.50,
                    aug_seed_base=9_200_000 + k * 1000, select_seed=9_300_000 + k * 1000, use_priority=True,
                )
                post_h = evaluator.measure_health(model)
                delta_h = {mk: float(post_h[mk] - pre_h[mk]) for mk in ("centered_rank", "cka_drift", "neighbors", "regime_margin_min")}
                core.atomic_json(CAL_DIR / f"cal_blk{k:02d}_a{a:02d}.json", {
                    "block": k, "mode": blk["mode"], "action": {"updates": a, "replay": 0.50},
                    "telemetry": telemetry, "pre_health": pre_h, "post_health": post_h, "delta_health": delta_h,
                })
                del b_clone
            core.restore_plant(parent_plant, model, opt, scaler)
            del parent_plant, parent_buf
            print(f"  [Stage 0] Completed 6 balanced disjoint branches at cal blk {k} ({blk['mode']})", flush=True)

        # Advance parent so later checkpoints (blk 3, 4) represent drifted mid-stream states
        adv_u = 8 if blk["mode"] == "dwell" else 12
        execute_subsampled_block(
            model, opt, scaler, buf, None, 32, all_imgs, sub_idx, z_sub, scores_sub, int(blk["regime"]),
            n_steps=adv_u, replay_ratio=0.50,
            aug_seed_base=9_400_000 + k * 1000, select_seed=9_500_000 + k * 1000, use_priority=True,
        )
        del all_imgs

    del model, opt, scaler, ref_model, buf, evaluator, loader
    gc.collect()
    torch.cuda.empty_cache()
    print("[Stage 0] Strictly disjoint 24-branch Ridge calibration COMPLETE.\n", flush=True)


def load_subsampled_seed_bundle(pool: ThreadPoolExecutor, stream_tag: str, seed: int):
    """Loads stream + evaluator + initial plant + ONLY M=128 subsampled ViT-B/16 z_ref per block (8x faster!)."""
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

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    sub_rng = np.random.default_rng(777_000 + SUBSAMPLE_M + seed * 17)
    sub_idx_by_blk: list[np.ndarray] = []
    z_sub_raw_by_blk: list[torch.Tensor] = []
    t_zref_gpu = 0.0
    for k, blk_info in enumerate(stream["blocks"]):
        if stream_tag == "s16":
            imgs = s16.decode_s16_block(loader, blk_info, seed)
        else:
            flat_ids = [idx for ids in blk_info["batches"] for idx in ids]
            imgs = loader.decode_uint8(flat_ids, jitter=False, seed=0)
        m_k = min(SUBSAMPLE_M, len(imgs))
        s_idx = sub_rng.choice(len(imgs), size=m_k, replace=False)
        sub_idx_by_blk.append(s_idx)
        torch.cuda.synchronize()
        tz0 = perf_counter()
        z_raw = core.embed_uint8(model, imgs[s_idx], batch_size=32)
        torch.cuda.synchronize()
        t_zref_gpu += perf_counter() - tz0
        z_sub_raw_by_blk.append(z_raw)
        del imgs

    ref_mean = z_sub_raw_by_blk[0].mean(dim=0)
    z_sub_by_blk = [core.center_normalize(z, ref_mean) for z in z_sub_raw_by_blk]
    sim0 = z_sub_by_blk[0] @ z_sub_by_blk[0].T
    sim0.fill_diagonal_(-1.0)
    tau_dedup = 0.5 * (float(np.percentile(sim0.amax(dim=1).numpy(), 99)) + 1.0)

    del model, opt, scaler, z_sub_raw_by_blk
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[{stream_tag} s{seed}] Loaded M={SUBSAMPLE_M} z_ref in {t_zref_gpu:.1f}s GPU (tau={tau_dedup:.4f})", flush=True)
    return stream, sub_idx_by_blk, z_sub_by_blk, t_zref_gpu, loader, evaluator, initial_plant, init_h, init_p, init_ft, tau_dedup


def run_consolidated_arm(
    *,
    out_path: Path,
    stream_tag: str,
    seed: int,
    arm_name: str,
    kind: str,  # "R5_final", "R4_matched", "R2_fixed", "R3b_fixed"
    compute_cost: float,
    fixed_updates: int,
    stream: dict[str, Any],
    sub_idx_by_blk: list[np.ndarray],
    z_sub_by_blk: list[torch.Tensor],
    t_zref_gpu: float,
    loader: core.ImageLoader,
    evaluator: core.FMPC1Evaluator,
    initial_plant: dict[str, Any],
    init_h: dict[str, Any],
    init_p: dict[str, Any],
    init_ft: dict[str, float],
    tau_dedup: float,
    probe_every: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"[{stream_tag} s{seed}] Skipping completed: {arm_name}", flush=True)
        return

    t0 = perf_counter()
    n_blocks = len(stream["blocks"])
    print(f"\n[{stream_tag} s{seed}] Running {arm_name} ({kind}, c={compute_cost:.2f}, M={SUBSAMPLE_M})", flush=True)

    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(initial_plant, model, opt, scaler)

    if stream_tag == "P121" and seed == 1:
        buf_seed, seed_mult = 202604, 0
    else:
        buf_seed, seed_mult = 202604 + seed * 100, seed * 1_000_000

    buf_naive = core.StreamingFilterBuffer(capacity=core.BUFFER_CAPACITY, mode="uniform", seed=buf_seed) if kind == "R2_fixed" else None
    buf_dedup = f2.DedupReservoirBuffer(capacity=core.BUFFER_CAPACITY, dedup_threshold=tau_dedup, seed=buf_seed) if kind != "R2_fixed" else None

    mpc = None
    if kind in ("R5_final", "R4_matched"):
        mpc = FinalConsolidatedMPC(
            init_h, CAL_DIR,
            use_health=(kind == "R5_final"),
            compute_cost=compute_cost,
            action_updates=WIDE_ACTIONS,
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
    online_forecasts: list[dict[str, Any]] = []

    for blk_info in stream["blocks"]:
        k = int(blk_info["block"])
        if stream_tag == "s16":
            all_imgs = s16.decode_s16_block(loader, blk_info, seed)
        else:
            flat_ids = [idx for ids in blk_info["batches"] for idx in ids]
            all_imgs = loader.decode_uint8(flat_ids, jitter=False, seed=0)

        sub_idx = sub_idx_by_blk[k]
        z_sub = z_sub_by_blk[k]
        scores_sub = None
        telemetry = {"incoming_novelty": 0.0, "within_block_redundancy": 0.0, "info_density": 0.0}
        t_score = 0.0
        if buf_dedup is not None:
            scores_sub, telemetry, t_score = p5.score_from_cached_zref(z_sub, buf_dedup)

        mpc_info = None
        if mpc is not None:
            action, mpc_info = mpc.plan(k, cur_h, telemetry, buf_size=len(buf_dedup.images))  # type: ignore[union-attr]
            cum_mpc_s += mpc_info["mpc_seconds"]
            u_req, r_req = int(action["updates"]), float(action["replay"])
        else:
            u_req = int(fixed_updates)
            r_req = 0.0 if k == 0 else 0.50

        step_log = execute_subsampled_block(
            model, opt, scaler, buf_dedup, buf_naive, len(blk_info["batches"]),
            all_imgs, sub_idx if buf_dedup is not None else None,
            z_sub if buf_dedup is not None else None, scores_sub, int(blk_info["regime"]),
            n_steps=u_req, replay_ratio=r_req,
            aug_seed_base=500_000 + seed_mult + k * 1000,
            select_seed=600_000 + seed_mult + k * 1000,
            use_priority=(kind != "R2_fixed"),
        )
        del all_imgs
        if (k + 1) % 10 == 0:
            gc.collect()

        cum_updates += step_log["updates"]
        cum_train_s += step_log["seconds_train"]
        cum_filter_s += t_score + step_log["seconds_ingest"]

        do_probe = ((k + 1) % probe_every == 0) or (k == n_blocks - 1)
        need_health = (kind == "R5_final" and step_log["updates"] > 0) or do_probe or (k == n_blocks - 1)
        if need_health and step_log["updates"] > 0:
            t_m0 = perf_counter()
            h_now = evaluator.measure_health(model)
            cum_monitor_s += perf_counter() - t_m0
        else:
            h_now = cur_h

        fc_log = None
        if mpc is not None:
            fc_log = mpc.observe_transition(cur_h, telemetry, step_log["updates"], h_now)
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
            "cum_updates": cum_updates,
            "cum_train_s": cum_train_s, "cum_filter_s": cum_filter_s, "cum_mpc_s": cum_mpc_s, "cum_monitor_s": cum_monitor_s,
            "mean_loss": step_log["mean_loss"], "telemetry": telemetry, "buffer": step_log["buffer"],
            "mpc_info": mpc_info, "forecast": fc_log, "health": h_now, "probes": p_now, "probes_fresh": do_probe,
        })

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
    summ["t_zref_gpu_s"] = t_zref_gpu if kind != "R2_fixed" else 0.0
    summ["mean_finetune20"] = end_ft["mean_finetune20"]
    summ["total_wall_s"] = perf_counter() - t0

    # Compute exact online Ridge RMSE & MAE skill vs persistence for R5_final
    ridge_skill: dict[str, dict[str, float]] = {}
    if kind == "R5_final":
        act_fc = [f for f in online_forecasts if f["updates"] > 0]
        for mk in ("cka_drift", "centered_rank"):
            sq_m = [f["sq_err"][mk] for f in act_fc]
            sq_p = [f["real"][mk] ** 2 for f in act_fc]
            ae_m = [f["abs_err"][mk] for f in act_fc]
            ae_p = [abs(f["real"][mk]) for f in act_fc]
            rmse_m, rmse_p = float(np.sqrt(np.mean(sq_m))), float(np.sqrt(np.mean(sq_p)))
            mae_m, mae_p = float(np.mean(ae_m)), float(np.mean(ae_p))
            ridge_skill[mk] = {
                "n_active": len(act_fc),
                "rmse_model": rmse_m, "rmse_persistence": rmse_p,
                "rmse_skill_pct": 100.0 * (1.0 - rmse_m / max(1e-12, rmse_p)),
                "mae_model": mae_m, "mae_persistence": mae_p,
                "mae_skill_pct": 100.0 * (1.0 - mae_m / max(1e-12, mae_p)),
            }
    summ["ridge_online_skill"] = ridge_skill

    core.atomic_json(out_path, {
        "stream": stream_tag, "seed": seed, "arm": arm_name, "kind": kind,
        "compute_cost": compute_cost, "subsample_m": SUBSAMPLE_M, "tau_dedup": tau_dedup,
        "summary": summ, "init_finetune20": init_ft, "endpoint_finetune20": end_ft,
        "online_forecasts": online_forecasts, "rows": rows,
    })
    e = rows[-1]
    ft0, ft1 = init_ft["mean_finetune20"] * 100.0, end_ft["mean_finetune20"] * 100.0
    sk_str = ""
    if ridge_skill:
        sk_str = f" | RMSE_sk(CKA={ridge_skill['cka_drift']['rmse_skill_pct']:+.1f}%, cR={ridge_skill['centered_rank']['rmse_skill_pct']:+.1f}%)"
    print(
        f"  [{stream_tag} s{seed}] DONE {arm_name:<22} upd={e['cum_updates']:4d} | "
        f"cR={e['health']['centered_rank']:5.1f} cka={e['health']['cka_drift']:.3f} | "
        f"Lin={e['probes']['mean_linear']*100:5.2f}% kNN={e['probes']['mean_knn']*100:5.2f}% | "
        f"FT20={ft1:5.2f}% ({ft1-ft0:+.2f}pp){sk_str} ({summ['total_wall_s']/60:.1f}m)",
        flush=True,
    )


def main() -> None:
    core.set_determinism()
    torch.set_num_threads(1)
    t_all = perf_counter()
    print(f"Starting Final 5-Seed Consolidation Suite (Core + Matched-Compute, M={SUBSAMPLE_M}, c=0.60, Disjoint Cal) at {datetime.now().isoformat(timespec='seconds')}", flush=True)

    # Stage 0: Strictly Disjoint Calibration Prior
    with ThreadPoolExecutor(max_workers=4) as pool:
        build_strictly_disjoint_calibration(pool)

    # Stage 1: s16 Seeds 1-5 (R5-Final c=0.60 + R4-Matched c=0.60)
    for sd in SEEDS:
        out_dir = OUT_BASE / f"s16_s{sd}"
        if all((out_dir / f"{a}.json").exists() for a in ("r5_final_c0p60", "r4_matched_c0p60")):
            print(f"[s16 s{sd}] All runs complete — skipping bundle load.", flush=True)
            continue
        with ThreadPoolExecutor(max_workers=4) as pool:
            bundle = load_subsampled_seed_bundle(pool, "s16", sd)
            stream, s_idx, z_sub, t_zref, loader, ev, plant, init_h, init_p, init_ft, tau = bundle
            common = dict(
                stream_tag="s16", seed=sd, stream=stream, sub_idx_by_blk=s_idx, z_sub_by_blk=z_sub,
                t_zref_gpu=t_zref, loader=loader, evaluator=ev, initial_plant=plant,
                init_h=init_h, init_p=init_p, init_ft=init_ft, tau_dedup=tau, probe_every=2,
            )
            run_consolidated_arm(out_path=out_dir / "r5_final_c0p60.json", arm_name="r5_final_c0p60", kind="R5_final", compute_cost=0.60, fixed_updates=0, **common)
            run_consolidated_arm(out_path=out_dir / "r4_matched_c0p60.json", arm_name="r4_matched_c0p60", kind="R4_matched", compute_cost=0.60, fixed_updates=0, **common)
            del stream, s_idx, z_sub, loader, ev, plant
            gc.collect()
            torch.cuda.empty_cache()

    # Stage 2: P1.2.1 Seeds 1-5 (R5-Final c=0.60 + R4-Matched c=0.60 + R4-ComputeMatched c=0.90 + R2_u8/R3b_u8 on Seeds 4-5)
    for sd in SEEDS:
        out_dir = OUT_BASE / f"p121_s{sd}"
        arms_need = ["r5_final_c0p60", "r4_matched_c0p60", "r4_comp_c0p90"]
        if sd in (4, 5):
            arms_need += ["r2_u8", "r3b_u8"]
        if all((out_dir / f"{a}.json").exists() for a in arms_need):
            print(f"[P121 s{sd}] All runs complete — skipping bundle load.", flush=True)
            continue
        with ThreadPoolExecutor(max_workers=4) as pool:
            bundle = load_subsampled_seed_bundle(pool, "P121", sd)
            stream, s_idx, z_sub, t_zref, loader, ev, plant, init_h, init_p, init_ft, tau = bundle
            common = dict(
                stream_tag="P121", seed=sd, stream=stream, sub_idx_by_blk=s_idx, z_sub_by_blk=z_sub,
                t_zref_gpu=t_zref, loader=loader, evaluator=ev, initial_plant=plant,
                init_h=init_h, init_p=init_p, init_ft=init_ft, tau_dedup=tau, probe_every=5,
            )
            run_consolidated_arm(out_path=out_dir / "r5_final_c0p60.json", arm_name="r5_final_c0p60", kind="R5_final", compute_cost=0.60, fixed_updates=0, **common)
            run_consolidated_arm(out_path=out_dir / "r4_matched_c0p60.json", arm_name="r4_matched_c0p60", kind="R4_matched", compute_cost=0.60, fixed_updates=0, **common)
            run_consolidated_arm(out_path=out_dir / "r4_comp_c0p90.json", arm_name="r4_comp_c0p90", kind="R4_matched", compute_cost=0.90, fixed_updates=0, **common)
            if sd in (4, 5):
                run_consolidated_arm(out_path=out_dir / "r2_u8.json", arm_name="r2_u8", kind="R2_fixed", compute_cost=0.0, fixed_updates=8, **common)
                run_consolidated_arm(out_path=out_dir / "r3b_u8.json", arm_name="r3b_u8", kind="R3b_fixed", compute_cost=0.0, fixed_updates=8, **common)
            del stream, s_idx, z_sub, loader, ev, plant
            gc.collect()
            torch.cuda.empty_cache()

    print(
        f"\nFINAL 5-SEED CONSOLIDATION SUITE COMPLETE in {(perf_counter()-t_all)/60:.1f} min "
        f"({datetime.now().isoformat(timespec='seconds')})",
        flush=True,
    )


if __name__ == "__main__":
    main()
