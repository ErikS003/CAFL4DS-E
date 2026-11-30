"""Queued 2-Metric H=1 + Decay(0.90) Ablation: CKA Drift + Centered RankMe (`w_cka=0.45, w_cr=0.25`).

Runs `mpc_h1_cka_crank` across 5 seeds on BOTH `s16` (~18 min) and `P1.2.1` (~1.1 hrs),
matching the exact seeds, streams, dedup thresholds, and 5-task `finetune20` evaluation of
`run_h1_3metric_5seed.py` (zero .pt checkpoints, atomic JSON skip-if-exists):

  - Targets: (`centered_rank`, `cka_drift`)  [drops BOTH `regime_margin_min` AND `neighbors`]
  - Feature map: 8-dim action-conditioned bilinear (`u, u*r, u*nov, u*red, u*r*nov, u*r*red, u*c_rel, u*cka`)
  - Rate reward: `rate_val = -0.45 * (d_cka + 0.35 * d_cka^2) + 0.25 * d_cr`
  - Exponential forgetting: `decay = 0.90`, `horizon = 1`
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

SEEDS = (1, 2, 3, 4, 5)
ARM_NAME = "mpc_h1_cka_crank"


class DriftRateH1CkaCrankMPC(f3.DriftRateHealthMPC):
    """2-metric H=1 predictive controller (`cka_drift` + `centered_rank`, `w_cka=0.45, w_cr=0.25`, `decay=0.90`)."""

    TARGETS = ("centered_rank", "cka_drift")

    def __init__(
        self,
        init_health: dict[str, Any],
        phase2_dir: Path,
        *,
        budget_cap: int = 192,
        total_blocks: int = 16,
        compute_cost_per_12: float = 0.62,
        decay: float = 0.90,
        w_cka: float = 0.45,
        q_cka: float = 0.35,
        w_cr: float = 0.25,
    ):
        self.decay = float(decay)
        self.w_cka = float(w_cka)
        self.q_cka = float(q_cka)
        self.w_cr = float(w_cr)
        super().__init__(
            init_health,
            phase2_dir,
            budget_cap=budget_cap,
            total_blocks=total_blocks,
            compute_cost_per_12=compute_cost_per_12,
        )
        self.horizon = 1

    def _featurize(self, health: dict[str, float], telemetry: dict[str, float], a: int, r: float) -> np.ndarray:
        u = float(a) / 24.0
        if u <= 0.0:
            return np.zeros(8, dtype=np.float64)
        nov = float(telemetry["incoming_novelty"])
        red = float(telemetry["within_block_redundancy"])
        c_rel = float(health["centered_rank"]) / max(1.0, self.init_h["centered_rank"])
        cka = float(health["cka_drift"])
        return np.array(
            [u, u * r, u * nov, u * red, u * r * nov, u * r * red, u * c_rel, u * cka],
            dtype=np.float64,
        )

    def observe_transition(
        self,
        pre_health: dict[str, float],
        telemetry: dict[str, float],
        a: int,
        r: float,
        post_health: dict[str, float],
    ) -> dict[str, float]:
        pred = self.predict_delta(pre_health, telemetry, a, r)
        real = {k: float(post_health[k] - pre_health[k]) for k in self.TARGETS}
        errors = {k: abs(pred[k] - real[k]) for k in self.TARGETS}
        self.cum_updates_seen += int(a)
        if a > 0:
            self.weights = [self.decay * w for w in self.weights]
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
                replay_mult = 0.78 if buf_size < 64 else (1.15 if r > 0.0 else 0.92)
                learn_val = 1.45 * u_eff * info_ratio * replay_mult

                sat_scale = 1.0 + 0.25 * min(2.0, self.cum_updates_seen / 160.0)
                upd_cost = self.compute_cost * sat_scale * u12

                d_cka = max(0.0, delta["cka_drift"]) / self.delta_scales["cka_drift"]
                d_cr = delta["centered_rank"] / self.delta_scales["centered_rank"]
                rate_val = -self.w_cka * (d_cka + self.q_cka * d_cka * d_cka) + self.w_cr * d_cr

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


def execute_arm(
    *,
    stream_tag: str,
    seed: int,
    out_path: Path,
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
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"[{stream_tag} s{seed}] Skipping completed arm: {ARM_NAME}", flush=True)
        return

    t0 = perf_counter()
    n_blocks = len(stream["blocks"])
    print(f"\n[{stream_tag} s{seed}] Running {ARM_NAME} (H=1, decay=0.90, w_cka=0.45, w_cr=0.25, cap={budget_cap}, tau={tau_dedup:.4f})", flush=True)
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(initial_plant, model, opt, scaler)

    if stream_tag == "P121" and seed == 1:
        buf_seed, seed_mult = 202604, 0
    else:
        buf_seed, seed_mult = 202604 + seed * 100, seed * 1_000_000

    buf = f2.DedupReservoirBuffer(capacity=core.BUFFER_CAPACITY, dedup_threshold=tau_dedup, seed=buf_seed)
    mpc = DriftRateH1CkaCrankMPC(
        init_h, s16.PHASE2_DIR, budget_cap=budget_cap, total_blocks=n_blocks, decay=0.90, w_cka=0.45, q_cka=0.35, w_cr=0.25
    )

    rows: list[dict[str, Any]] = [
        {
            "block": 0, "regime": -1, "mode": "init",
            "cum_updates": 0, "cum_train_s": 0.0, "cum_filter_s": 0.0, "cum_mpc_s": 0.0, "cum_monitor_s": 0.0,
            "health": init_h, "probes": init_p, "buffer": buf.diagnostics(),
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
        t_d0 = perf_counter()
        if stream_tag == "s16":
            all_imgs = s16.decode_s16_block(loader, blk_info, seed)
        else:
            flat_ids = [idx for ids in blk_info["batches"] for idx in ids]
            all_imgs = loader.decode_uint8(flat_ids, jitter=False, seed=0)
        t_dec = perf_counter() - t_d0

        scores, telemetry, t_flt = p5.score_from_cached_zref(z_ref, buf)
        action, mpc_info = mpc.plan(k, cur_h, telemetry, budget_rem, buf_size=len(buf.images))
        cum_mpc_s += mpc_info["mpc_seconds"]

        precomp = (all_imgs, z_ref, scores, telemetry, t_dec, t_flt)
        step_log = f3.execute_dedup_block_fast(
            model, opt, scaler, buf, blk_info, action,
            aug_seed_base=500_000 + seed_mult + k * 1000,
            select_seed=600_000 + seed_mult + k * 1000,
            precomputed=precomp,
        )
        del precomp, all_imgs
        if (k + 1) % 10 == 0:
            gc.collect()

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

        fc_log = mpc.observe_transition(cur_h, telemetry, step_log["updates"], float(action["replay"]), h_now)
        online_forecasts.append({"block": k, "updates": step_log["updates"], "replay": action["replay"], **fc_log})

        do_probe = ((k + 1) % probe_every == 0) or (k == n_blocks - 1)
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
            "mpc_info": mpc_info, "forecast": fc_log, "health": h_now, "probes": p_now, "probes_fresh": do_probe,
        })

        if stream_tag == "P121" and (((k + 1) % 20 == 0) or (k == n_blocks - 1)):
            print(
                f"  [P121 s{seed} cka_crank ] blk {k:02d} cum={cum_updates:3d} | "
                f"cR={h_now['centered_rank']:5.1f} nb={h_now['neighbors']:.3f} cka={h_now['cka_drift']:.3f} rM={h_now['regime_margin_min']:.4f} | "
                f"lin={p_now['mean_linear']*100:5.2f}% knn={p_now['mean_knn']*100:5.2f}% ({(perf_counter()-t0)/60:.1f}m)",
                flush=True,
            )

    t_ft0 = perf_counter()
    end_ft = h1.measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000 + seed * 100)
    ft_wall_s = perf_counter() - t_ft0

    del model, opt, scaler
    torch.cuda.empty_cache()

    summ = p12.summarize_phase1(rows)
    summ["total_mpc_s"] = cum_mpc_s
    summ["total_monitor_s"] = cum_monitor_s
    summ["finetune20_eval_s"] = ft_wall_s
    summ["mean_finetune20"] = end_ft["mean_finetune20"]
    summ["mean_ft20_disp"] = end_ft["mean_ft20_disp"]
    summ["total_wall_s"] = perf_counter() - t0
    summ["tau_dedup"] = tau_dedup
    core.atomic_json(out_path, {
        "seed": seed, "arm": ARM_NAME, "horizon": 1, "decay": 0.90,
        "weights": {"w_cka": 0.45, "q_cka": 0.35, "w_cr": 0.25},
        "targets": list(mpc.TARGETS),
        "summary": summ, "init_finetune20": init_ft, "endpoint_finetune20": end_ft,
        "online_forecasts": online_forecasts, "rows": rows,
    })
    e = rows[-1]
    dwell_u = sum(r["updates"] for r in rows[1:] if r["mode"] == "dwell")
    print(
        f"  [{stream_tag} s{seed}] DONE {ARM_NAME:<27} upd={e['cum_updates']:3d} (dwell={dwell_u:2d}) | "
        f"cR={e['health']['centered_rank']:5.1f} nb={e['health']['neighbors']:.3f} cka={e['health']['cka_drift']:.3f} | "
        f"lin={e['probes']['mean_linear']*100:5.2f}% knn={e['probes']['mean_knn']*100:5.2f}% ft20={end_ft['mean_finetune20']*100:5.2f}% frz={e['probes']['mean_frozen_linear']*100:5.2f}% ({summ['total_wall_s']/60:.1f}m)",
        flush=True,
    )


def run_s16_seed(seed: int) -> None:
    out_path = s16.seed_root(seed) / "ablation" / f"{ARM_NAME}.json"
    if out_path.exists():
        print(f"[s16 CKA+cRank Seed {seed}] Already complete — skipping.", flush=True)
        return
    # Reuse Step-0 init_finetune20 from already-saved mpc_h1_3metric.json if present (identical seed!)
    ref_path = s16.seed_root(seed) / "ablation" / "mpc_h1_3metric.json"
    ref_init_ft = core.read_json(ref_path)["init_finetune20"] if ref_path.exists() else None

    print(f"\n==================== s16 CKA+cRank (w=0.45/0.25) SEED {seed} ====================", flush=True)
    stream = core.build_dwell_stream(seed=seed, smoke=False)
    with ThreadPoolExecutor(max_workers=4) as pool:
        loader = core.ImageLoader(pool, stream["image_names"])
        evaluator = core.FMPC1Evaluator(pool, stream, smoke=False)
        model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
        initial_plant = core.pack_plant(model, opt, scaler)
        init_h = evaluator.measure_health(model)
        init_p = evaluator.measure_probes(model)
        init_ft = ref_init_ft if ref_init_ft is not None else h1.measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000 + seed * 100)

        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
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
        del model, opt, scaler
        torch.cuda.empty_cache()

        execute_arm(
            stream_tag="s16", seed=seed, out_path=out_path,
            stream=stream, zref_by_block=zref_by_block, loader=loader, evaluator=evaluator,
            initial_plant=initial_plant, init_h=init_h, init_p=init_p, init_ft=init_ft,
            tau_dedup=tau_dedup, budget_cap=192, probe_every=2,
        )
        del zref_by_block, loader, evaluator, initial_plant
        gc.collect()
        torch.cuda.empty_cache()


def run_p121_seed(seed: int) -> None:
    out_path = p5.seed_root(seed) / "ablation" / f"{ARM_NAME}.json"
    if out_path.exists():
        print(f"[P121 CKA+cRank Seed {seed}] Already complete — skipping.", flush=True)
        return
    ref_path = p5.seed_root(seed) / "ablation" / "mpc_h1_3metric.json"
    ref_init_ft = core.read_json(ref_path)["init_finetune20"] if ref_path.exists() else None

    print(f"\n==================== P1.2.1 CKA+cRank (w=0.45/0.25) SEED {seed} ====================", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        design, stream = p5.build_p121_stream_for_seed(pool, seed)
        loader = core.ImageLoader(pool, stream["image_names"], cache_limit=1024)
        evaluator = core.FMPC1Evaluator(pool, stream, smoke=False)
        model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
        initial_plant = core.pack_plant(model, opt, scaler)
        init_h = evaluator.measure_health(model)
        init_p = evaluator.measure_probes(model)
        init_ft = ref_init_ft if ref_init_ft is not None else h1.measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000 + seed * 100)

        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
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
        torch.cuda.empty_cache()

        execute_arm(
            stream_tag="P121", seed=seed, out_path=out_path,
            stream=stream, zref_by_block=zref_by_block, loader=loader, evaluator=evaluator,
            initial_plant=initial_plant, init_h=init_h, init_p=init_p, init_ft=init_ft,
            tau_dedup=tau_dedup, budget_cap=budget_cap, probe_every=5,
        )
        del zref_by_block, loader, evaluator, initial_plant
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    core.set_determinism()
    torch.set_num_threads(1)
    t0 = perf_counter()
    for s in SEEDS:
        run_s16_seed(s)
    for s in SEEDS:
        run_p121_seed(s)
    print(f"\nALL 10 CKA+cRank RUNS (5x s16 + 5x P1.2.1) COMPLETE in {(perf_counter() - t0)/60:.2f} min ({datetime.now().isoformat(timespec='seconds')})", flush=True)


if __name__ == "__main__":
    main()
