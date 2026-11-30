"""Chained Overnight Tesla T4 Reviewer-Proofing Ablations (Runs automatically after `run_t4_final_consolidation_5seed.py`):
  - Ablation B (~50m): Pure Cold-Start Live Ridge (0 offline calibration branches; activates live Ridge after 2 live blocks)
                       on s16 Seeds 1-3 + P1.2.1 Seeds 1-3 (c = 0.60, M = 128, Wide {0..32}, uncapped) [6 runs]
  - Ablation C (~45m): No Open-Loop Taper (`sat_scale == 1.0` constant) at c = 0.75 on P1.2.1 Seeds 1-2 (R4 vs R5) [4 runs]
  - Ablation A (~2.8h): 3-Seed Uncapped Wide Clean-Cost Pareto Frontier (c in {1.00, 0.75, 0.50}, R4 vs R5, M = 128,
                        strictly disjoint calibration prior) on P1.2.1 Seeds 1-3 [18 runs] -> pairs with 5-seed c=0.60!

All runs save atomically with skip-if-exists under `results/t4_final_5seed/ablations_abc/` (zero .pt saved).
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
import run_fmpc3_p121_5seed as p5
import run_fmpc3_s16_5seed as s16
import run_h1_3metric_5seed as h1
import run_t4_final_consolidation_5seed as fin


OUT_ABC = fin.OUT_BASE / "ablations_abc"


class AblationConsolidatedMPC(fin.FinalConsolidatedMPC):
    """Extends FinalConsolidatedMPC with `cold_start` (0 offline prior) and `use_sat_scale` toggle."""

    def __init__(
        self,
        init_health: dict[str, Any],
        cal_dir: Path,
        *,
        use_health: bool = True,
        cold_start: bool = False,
        use_sat_scale: bool = True,
        compute_cost: float = 0.60,
        action_updates: tuple[int, ...] = fin.WIDE_ACTIONS,
        decay: float = 0.90,
        w_cka: float = 0.45,
        q_cka: float = 0.35,
        w_cr: float = 0.25,
        ridge_alpha: float = 1.0,
    ):
        self.cold_start = bool(cold_start)
        self.use_sat_scale = bool(use_sat_scale)
        # Skip loading offline calibration if cold_start=True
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
        self.X_hist = []
        self.Y_hist = {k: [] for k in self.TARGETS}
        self.weights = []
        self.models = {}
        self.obs_info = []
        self.cum_updates_seen = 0

        if self.use_health and (not self.cold_start):
            self._load_disjoint_calibration(cal_dir)
            self._refit()

    def predict_delta(self, health: dict[str, float], telemetry: dict[str, float], a: int) -> dict[str, float]:
        if (not self.use_health) or a <= 0 or len(self.X_hist) < 2 or (not self.models):
            return {k: 0.0 for k in self.TARGETS}
        feat = self._featurize(health, telemetry, a)
        return {k: float(feat @ self.models[k]) for k in self.TARGETS}

    def observe_transition(
        self, pre_health: dict[str, float], telemetry: dict[str, float], a: int, post_health: dict[str, float]
    ) -> dict[str, Any]:
        ridge_ready = bool(self.use_health and len(self.X_hist) >= 2 and self.models)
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
            if len(self.X_hist) >= 2:
                self._refit()
        return {"pred": pred, "real": real, "abs_err": abs_err, "sq_err": sq_err, "ridge_ready": ridge_ready}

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

                sat_scale = (1.0 + 0.25 * min(2.0, self.cum_updates_seen / 160.0)) if self.use_sat_scale else 1.0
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


def run_ablation_arm(
    *,
    out_path: Path,
    stream_tag: str,
    seed: int,
    arm_name: str,
    use_health: bool,
    cold_start: bool,
    use_sat_scale: bool,
    compute_cost: float,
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
    print(
        f"\n[{stream_tag} s{seed}] Running {arm_name} (health={use_health}, cold={cold_start}, sat={use_sat_scale}, c={compute_cost:.2f})",
        flush=True,
    )

    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(initial_plant, model, opt, scaler)

    if stream_tag == "P121" and seed == 1:
        buf_seed, seed_mult = 202604, 0
    else:
        buf_seed, seed_mult = 202604 + seed * 100, seed * 1_000_000

    buf_dedup = f2.DedupReservoirBuffer(capacity=core.BUFFER_CAPACITY, dedup_threshold=tau_dedup, seed=buf_seed)
    mpc = AblationConsolidatedMPC(
        init_h, fin.CAL_DIR,
        use_health=use_health,
        cold_start=cold_start,
        use_sat_scale=use_sat_scale,
        compute_cost=compute_cost,
        action_updates=fin.WIDE_ACTIONS,
        decay=0.90,
    )

    rows: list[dict[str, Any]] = [
        {
            "block": 0, "regime": -1, "mode": "init",
            "cum_updates": 0, "cum_train_s": 0.0, "cum_filter_s": 0.0, "cum_mpc_s": 0.0, "cum_monitor_s": 0.0,
            "health": init_h, "probes": init_p, "buffer": buf_dedup.diagnostics(),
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
        scores_sub, telemetry, t_score = p5.score_from_cached_zref(z_sub, buf_dedup)
        action, mpc_info = mpc.plan(k, cur_h, telemetry, buf_size=len(buf_dedup.images))
        cum_mpc_s += mpc_info["mpc_seconds"]
        u_req, r_req = int(action["updates"]), float(action["replay"])

        step_log = fin.execute_subsampled_block(
            model, opt, scaler, buf_dedup, None, len(blk_info["batches"]),
            all_imgs, sub_idx, z_sub, scores_sub, int(blk_info["regime"]),
            n_steps=u_req, replay_ratio=r_req,
            aug_seed_base=500_000 + seed_mult + k * 1000,
            select_seed=600_000 + seed_mult + k * 1000,
            use_priority=True,
        )
        del all_imgs
        if (k + 1) % 10 == 0:
            gc.collect()

        cum_updates += step_log["updates"]
        cum_train_s += step_log["seconds_train"]
        cum_filter_s += t_score + step_log["seconds_ingest"]

        do_probe = ((k + 1) % probe_every == 0) or (k == n_blocks - 1)
        need_health = (use_health and step_log["updates"] > 0) or do_probe or (k == n_blocks - 1)
        if need_health and step_log["updates"] > 0:
            t_m0 = perf_counter()
            h_now = evaluator.measure_health(model)
            cum_monitor_s += perf_counter() - t_m0
        else:
            h_now = cur_h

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

    del opt, scaler, buf_dedup
    gc.collect()
    torch.cuda.empty_cache()

    end_ft = h1.measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000 + seed * 100)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    summ = p12.summarize_phase1(rows)
    summ["total_mpc_s"] = cum_mpc_s
    summ["total_monitor_s"] = cum_monitor_s
    summ["t_zref_gpu_s"] = t_zref_gpu
    summ["mean_finetune20"] = end_ft["mean_finetune20"]
    summ["total_wall_s"] = perf_counter() - t0

    ridge_skill: dict[str, dict[str, float]] = {}
    if use_health:
        act_fc = [f for f in online_forecasts if f["updates"] > 0 and f.get("ridge_ready", True)]
        if act_fc:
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
        "stream": stream_tag, "seed": seed, "arm": arm_name,
        "use_health": use_health, "cold_start": cold_start, "use_sat_scale": use_sat_scale,
        "compute_cost": compute_cost, "subsample_m": fin.SUBSAMPLE_M, "tau_dedup": tau_dedup,
        "summary": summ, "init_finetune20": init_ft, "endpoint_finetune20": end_ft,
        "online_forecasts": online_forecasts, "rows": rows,
    })
    e = rows[-1]
    ft0, ft1 = init_ft["mean_finetune20"] * 100.0, end_ft["mean_finetune20"] * 100.0
    sk_str = ""
    if ridge_skill:
        sk_str = f" | RMSE_sk(CKA={ridge_skill['cka_drift']['rmse_skill_pct']:+.1f}%, cR={ridge_skill['centered_rank']['rmse_skill_pct']:+.1f}%)"
    print(
        f"  [{stream_tag} s{seed}] DONE {arm_name:<24} upd={e['cum_updates']:4d} | "
        f"cR={e['health']['centered_rank']:5.1f} cka={e['health']['cka_drift']:.3f} | "
        f"Lin={e['probes']['mean_linear']*100:5.2f}% kNN={e['probes']['mean_knn']*100:5.2f}% | "
        f"FT20={ft1:5.2f}% ({ft1-ft0:+.2f}pp){sk_str} ({summ['total_wall_s']/60:.1f}m)",
        flush=True,
    )


def main() -> None:
    core.set_determinism()
    torch.set_num_threads(1)
    t_all = perf_counter()
    print(f"Starting Chained Overnight T4 Ablations A+B+C at {datetime.now().isoformat(timespec='seconds')}", flush=True)

    # ==================== ABLATION B (s16 part): Cold-Start Live Ridge on s16 Seeds 1-3 ====================
    for sd in (1, 2, 3):
        out_p = OUT_ABC / f"s16_s{sd}" / "r5_coldstart_c0p60.json"
        if out_p.exists():
            print(f"[s16 s{sd}] Skipping completed coldstart", flush=True)
            continue
        with ThreadPoolExecutor(max_workers=4) as pool:
            bundle = fin.load_subsampled_seed_bundle(pool, "s16", sd)
            stream, s_idx, z_sub, t_zref, loader, ev, plant, init_h, init_p, init_ft, tau = bundle
            run_ablation_arm(
                out_path=out_p, stream_tag="s16", seed=sd, arm_name="r5_coldstart_c0p60",
                use_health=True, cold_start=True, use_sat_scale=True, compute_cost=0.60,
                stream=stream, sub_idx_by_blk=s_idx, z_sub_by_blk=z_sub, t_zref_gpu=t_zref,
                loader=loader, evaluator=ev, initial_plant=plant, init_h=init_h, init_p=init_p,
                init_ft=init_ft, tau_dedup=tau, probe_every=2,
            )
            del stream, s_idx, z_sub, loader, ev, plant
            gc.collect()
            torch.cuda.empty_cache()

    # ==================== P1.2.1 SEEDS 1-3: SHARED M=128 BUNDLE FOR B (ColdStart) + C (NoSat) + A (Pareto c=1.0,0.75,0.50) ====================
    for sd in (1, 2, 3):
        out_dir = OUT_ABC / f"p121_s{sd}"
        specs: list[tuple[str, bool, bool, bool, float]] = [
            # Ablation B: Cold-Start Live Ridge (0 offline prior, c=0.60)
            ("r5_coldstart_c0p60", True, True, True, 0.60),
        ]
        if sd in (1, 2):
            # Ablation C: No open-loop sat_scale (constant c=0.75, R4 vs R5)
            specs += [
                ("r4_nosat_c0p75", False, False, False, 0.75),
                ("r5_nosat_c0p75", True, False, False, 0.75),
            ]
        # Ablation A: 3-Seed Uncapped Wide Clean-Cost Pareto (c in {1.00, 0.75, 0.50}, R4 vs R5)
        for c in (1.00, 0.75, 0.50):
            ctag = f"{c:.2f}".replace(".", "p")
            specs += [
                (f"r4_pareto_c{ctag}", False, False, True, c),
                (f"r5_pareto_c{ctag}", True, False, True, c),
            ]

        if all((out_dir / f"{s[0]}.json").exists() for s in specs):
            print(f"[P121 s{sd}] All A+B+C runs complete — skipping bundle load.", flush=True)
            continue

        with ThreadPoolExecutor(max_workers=4) as pool:
            bundle = fin.load_subsampled_seed_bundle(pool, "P121", sd)
            stream, s_idx, z_sub, t_zref, loader, ev, plant, init_h, init_p, init_ft, tau = bundle
            common = dict(
                stream_tag="P121", seed=sd, stream=stream, sub_idx_by_blk=s_idx, z_sub_by_blk=z_sub,
                t_zref_gpu=t_zref, loader=loader, evaluator=ev, initial_plant=plant,
                init_h=init_h, init_p=init_p, init_ft=init_ft, tau_dedup=tau, probe_every=5,
            )
            for arm_name, use_h, cold, sat, c_val in specs:
                run_ablation_arm(
                    out_path=out_dir / f"{arm_name}.json", arm_name=arm_name,
                    use_health=use_h, cold_start=cold, use_sat_scale=sat, compute_cost=c_val, **common,
                )
            del stream, s_idx, z_sub, loader, ev, plant
            gc.collect()
            torch.cuda.empty_cache()

    print(
        f"\nOVERNIGHT T4 ABLATIONS A+B+C COMPLETE in {(perf_counter()-t_all)/60:.1f} min "
        f"({datetime.now().isoformat(timespec='seconds')})",
        flush=True,
    )


if __name__ == "__main__":
    main()
