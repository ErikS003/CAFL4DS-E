"""Queued H=1 + Decay(0.90) Health-Signal Ablation Suite across 5 Seeds on BOTH s16 & P1.2.1.

Runs 3 strictly 1-step (H=1) online predictive controllers with exponential forgetting (decay=0.90),
sharing cached Step-0 `z_ref` once per seed (zero redundant embedding passes, zero .pt checkpoints):

  1. mpc_h1_3metric    : 3-metric base (`centered_rank`, `neighbors`, `cka_drift`; drops `regime_margin_min`)
  2. mpc_h1_cka_only   : CKA drift ONLY (`cka_drift`, 7-feature bilinear map, w=0.45, q=0.35)
  3. mpc_h1_crank_only : Centered RankMe ONLY (`centered_rank`, 7-feature bilinear map, mirror w=0.45, q=0.35)

All 3 run on `s16` (5 seeds, ~48 min total) first, then `P1.2.1` (5 seeds, ~2.5 hrs total).
Every arm saves atomically with skip-if-exists (`< 4 MB` total disk).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime
import gc
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score
import torch
import torch.nn as nn

import fmpc1_core as core
import run_fmpc1 as p12
import run_fmpc2 as f2
import run_fmpc3 as f3
import run_fmpc3_p121_5seed as p5
import run_fmpc3_s16_5seed as s16


def measure_endpoint_finetune(
    model: torch.nn.Module,
    evaluator: core.FMPC1Evaluator,
    *,
    steps: int = 20,
    seed: int = 2026,
) -> dict[str, float]:
    """Exact cafl4ds/single_image_forecast.py fine_tune recipe generalized to all 5 AuditBank tasks.

    Clones `model.encoder`, attaches a fresh linear head per task, runs `steps` supervised AdamW
    updates (encoder lr=1e-5, head lr=1e-3, wd=0.05, batch=32, clip=1.0), and reports balanced accuracy
    on the held-out query split + L2 encoder parameter displacement. Strictly a posteriori.
    """
    bank = evaluator.audit_bank
    was_training = model.training
    encoder = model.encoder
    orig_sd = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
    orig_req_grad = [p.requires_grad for p in encoder.parameters()]
    scores: dict[str, float] = {}
    ft_vals: list[float] = []
    disp_vals: list[float] = []

    try:
        for t_i, (task, y_raw) in enumerate(bank.labels.items()):
            classes = bank.classes[task]
            if len(classes) < 2:
                continue
            cls_to_idx = {c: idx for idx, c in enumerate(classes)}
            fit_idx = bank.fit[np.isin(y_raw[bank.fit], classes)]
            qry_idx = bank.query[np.isin(y_raw[bank.query], classes)]

            sup_u8 = bank.images[fit_idx]
            sup_y = torch.tensor([cls_to_idx[v] for v in y_raw[fit_idx]], dtype=torch.long, device=core.DEVICE)
            qry_u8 = bank.images[qry_idx]
            qry_y = np.array([cls_to_idx[v] for v in y_raw[qry_idx]], dtype=np.int64)

            gen = torch.Generator().manual_seed(seed + t_i * 31)
            with torch.random.fork_rng(devices=[core.DEVICE]):
                torch.manual_seed(seed + t_i * 31)
                encoder.load_state_dict(orig_sd)
                encoder.requires_grad_(True).train()
                head = nn.Linear(encoder.embed_dim, len(classes)).to(core.DEVICE)
                opt = torch.optim.AdamW(
                    [{"params": encoder.parameters(), "lr": 1e-5}, {"params": head.parameters(), "lr": 1e-3}],
                    weight_decay=0.05,
                )
                scaler = torch.amp.GradScaler(core.DEVICE, init_scale=128.0)

                bs = min(32, len(sup_y))
                for _ in range(steps):
                    pick = torch.randperm(len(sup_y), generator=gen)[:bs]
                    xb = sup_u8[pick].to(core.DEVICE, non_blocking=True).float().div_(255.0)
                    yb = sup_y[pick]
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(core.DEVICE, dtype=torch.float16):
                        logits = head(encoder.embed(xb))
                        loss = nn.functional.cross_entropy(logits, yb)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_([*encoder.parameters(), *head.parameters()], 1.0)
                    scaler.step(opt)
                    scaler.update()

                encoder.eval()
                preds_list = []
                with torch.no_grad(), torch.autocast(core.DEVICE, dtype=torch.float16):
                    for chunk in qry_u8.split(32):
                        xb = chunk.to(core.DEVICE, non_blocking=True).float().div_(255.0)
                        preds_list.append(head(encoder.embed(xb)).argmax(dim=1).cpu().numpy())
                preds = np.concatenate(preds_list, axis=0)
                bal_acc = float(balanced_accuracy_score(qry_y, preds))
                disp = float(
                    sum((p.detach().cpu() - orig_sd[name]).square().sum() for name, p in encoder.named_parameters()).sqrt().item()
                )
                scores[f"{task} finetune{steps}"] = bal_acc
                scores[f"{task} ft{steps}_disp"] = disp
                ft_vals.append(bal_acc)
                disp_vals.append(disp)
                del head, opt, scaler
                torch.cuda.empty_cache()

        scores[f"mean_finetune{steps}"] = float(np.mean(ft_vals)) if ft_vals else 0.0
        scores[f"mean_ft{steps}_disp"] = float(np.mean(disp_vals)) if disp_vals else 0.0
    finally:
        encoder.load_state_dict(orig_sd)
        for p, rg in zip(encoder.parameters(), orig_req_grad, strict=True):
            p.requires_grad_(rg)
        del orig_sd
        gc.collect()
        torch.cuda.empty_cache()
        model.train(was_training)
    return scores


SEEDS = (1, 2, 3, 4, 5)
ARMS = (
    "mpc_h1_3metric",
    "mpc_h1_cka_only",
    "mpc_h1_crank_only",
    "mpc_h1_3metric_plus_sslloss",
)


class DriftRateH1DecayMPC(f3.DriftRateHealthMPC):
    """Configurable strictly H=1 online predictive controller with exponential forgetting (decay=0.90)."""

    def __init__(
        self,
        init_health: dict[str, Any],
        phase2_dir: Path,
        *,
        mode: str = "3metric",  # "3metric", "cka_only", "crank_only", "3metric_sslloss"
        budget_cap: int = 192,
        total_blocks: int = 16,
        compute_cost_per_12: float = 0.62,
        decay: float = 0.90,
    ):
        self.mode = mode
        self.decay = float(decay)
        if mode == "3metric":
            self.TARGETS = ("centered_rank", "neighbors", "cka_drift")
        elif mode == "cka_only":
            self.TARGETS = ("cka_drift",)
        elif mode == "crank_only":
            self.TARGETS = ("centered_rank",)
        elif mode == "3metric_sslloss":
            self.TARGETS = ("centered_rank", "neighbors", "cka_drift", "alignment")
        else:
            raise ValueError(f"Unknown mode: {mode}")

        super().__init__(
            init_health,
            phase2_dir,
            budget_cap=budget_cap,
            total_blocks=total_blocks,
            compute_cost_per_12=compute_cost_per_12,
        )
        self.delta_scales["alignment"] = 0.015  # Natural 1-block delta scale of audit SSL alignment (-loss)
        self.horizon = 1  # Strictly 1-step myopic predictive control (no multi-step lookahead!)

    def _featurize(self, health: dict[str, float], telemetry: dict[str, float], a: int, r: float) -> np.ndarray:
        """Action-conditioned bilinear feature map matching self.mode (strictly zero when a == 0)."""
        u = float(a) / 24.0
        n_dim = 10 if self.mode == "3metric_sslloss" else (9 if self.mode == "3metric" else 7)
        if u <= 0.0:
            return np.zeros(n_dim, dtype=np.float64)
        nov = float(telemetry["incoming_novelty"])
        red = float(telemetry["within_block_redundancy"])
        base = [u, u * r, u * nov, u * red, u * r * nov, u * r * red]
        if self.mode == "3metric":
            c_rel = float(health["centered_rank"]) / max(1.0, self.init_h["centered_rank"])
            return np.array(base + [u * c_rel, u * float(health["neighbors"]), u * float(health["cka_drift"])], dtype=np.float64)
        if self.mode == "3metric_sslloss":
            c_rel = float(health["centered_rank"]) / max(1.0, self.init_h["centered_rank"])
            return np.array(
                base + [u * c_rel, u * float(health["neighbors"]), u * float(health["cka_drift"]), u * float(health["alignment"])],
                dtype=np.float64,
            )
        if self.mode == "cka_only":
            return np.array(base + [u * float(health["cka_drift"])], dtype=np.float64)
        c_rel = float(health["centered_rank"]) / max(1.0, self.init_h["centered_rank"])
        return np.array(base + [u * c_rel], dtype=np.float64)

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
        """Solve strictly 1-step (H=1) drift-rate predictive control over the 7 macro-actions."""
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
                has_buf = buf_size >= 64
                replay_mult = 0.78 if not has_buf else (1.15 if r > 0.0 else 0.92)
                learn_val = 1.45 * u_eff * info_ratio * replay_mult

                sat_scale = 1.0 + 0.25 * min(2.0, self.cum_updates_seen / 160.0)
                upd_cost = self.compute_cost * sat_scale * u12

                if self.mode == "3metric":
                    d_cka = max(0.0, delta["cka_drift"]) / self.delta_scales["cka_drift"]
                    d_nbr = delta["neighbors"] / self.delta_scales["neighbors"]
                    d_cr = delta["centered_rank"] / self.delta_scales["centered_rank"]
                    rate_val = -0.45 * (d_cka + 0.35 * d_cka * d_cka) + 0.28 * d_nbr + 0.12 * d_cr
                elif self.mode == "3metric_sslloss":
                    d_cka = max(0.0, delta["cka_drift"]) / self.delta_scales["cka_drift"]
                    d_nbr = delta["neighbors"] / self.delta_scales["neighbors"]
                    d_cr = delta["centered_rank"] / self.delta_scales["centered_rank"]
                    # Audit SSL loss = -alignment -> lowering SSL loss == increasing alignment
                    d_ssl_gain = delta["alignment"] / self.delta_scales["alignment"]
                    rate_val = (
                        -0.45 * (d_cka + 0.35 * d_cka * d_cka)
                        + 0.28 * d_nbr
                        + 0.12 * d_cr
                        + 0.30 * d_ssl_gain
                    )
                elif self.mode == "cka_only":
                    d_cka = max(0.0, delta["cka_drift"]) / self.delta_scales["cka_drift"]
                    rate_val = -0.45 * (d_cka + 0.35 * d_cka * d_cka)
                else:  # crank_only: exact mirror scale (w=0.45, quadratic penalty q=0.35 on rank drop)
                    d_cr = delta["centered_rank"] / self.delta_scales["centered_rank"]
                    d_loss = max(0.0, -d_cr)
                    rate_val = 0.45 * d_cr - 0.45 * 0.35 * d_loss * d_loss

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


def arm_mode(arm_name: str) -> str:
    return {
        "mpc_h1_3metric": "3metric",
        "mpc_h1_cka_only": "cka_only",
        "mpc_h1_crank_only": "crank_only",
        "mpc_h1_3metric_plus_sslloss": "3metric_sslloss",
    }[arm_name]


def execute_arm(
    *,
    stream_tag: str,
    seed: int,
    arm_name: str,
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
        print(f"[{stream_tag} s{seed}] Skipping completed arm: {arm_name}", flush=True)
        return

    t0 = perf_counter()
    n_blocks = len(stream["blocks"])
    print(f"\n[{stream_tag} s{seed}] Running {arm_name} (H=1, decay=0.90, cap={budget_cap}, tau={tau_dedup:.4f})", flush=True)
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(initial_plant, model, opt, scaler)

    if stream_tag == "P121" and seed == 1:
        buf_seed, seed_mult = 202604, 0
    else:
        buf_seed, seed_mult = 202604 + seed * 100, seed * 1_000_000

    buf = f2.DedupReservoirBuffer(capacity=core.BUFFER_CAPACITY, dedup_threshold=tau_dedup, seed=buf_seed)
    mpc = DriftRateH1DecayMPC(
        init_h, s16.PHASE2_DIR, mode=arm_mode(arm_name), budget_cap=budget_cap, total_blocks=n_blocks, decay=0.90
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
                f"  [P121 s{seed} {arm_name[7:]:<10}] blk {k:02d} cum={cum_updates:3d} | "
                f"cR={h_now['centered_rank']:5.1f} nb={h_now['neighbors']:.3f} cka={h_now['cka_drift']:.3f} rM={h_now['regime_margin_min']:.4f} | "
                f"lin={p_now['mean_linear']*100:5.2f}% knn={p_now['mean_knn']*100:5.2f}% ({(perf_counter()-t0)/60:.1f}m)",
                flush=True,
            )

    # Strictly a posteriori 5-task endpoint fine-tuning (exact cafl4ds recipe, 20 steps)
    del buf
    gc.collect()
    t_ft0 = perf_counter()
    end_ft = measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000 + seed * 100)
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
        "seed": seed, "arm": arm_name, "horizon": 1, "decay": 0.90, "targets": list(mpc.TARGETS),
        "summary": summ, "init_finetune20": init_ft, "endpoint_finetune20": end_ft,
        "online_forecasts": online_forecasts, "rows": rows,
    })
    e = rows[-1]
    dwell_u = sum(r["updates"] for r in rows[1:] if r["mode"] == "dwell")
    print(
        f"  [{stream_tag} s{seed}] DONE {arm_name:<27} upd={e['cum_updates']:3d} (dwell={dwell_u:2d}) | "
        f"cR={e['health']['centered_rank']:5.1f} nb={e['health']['neighbors']:.3f} cka={e['health']['cka_drift']:.3f} | "
        f"lin={e['probes']['mean_linear']*100:5.2f}% knn={e['probes']['mean_knn']*100:5.2f}% ft20={end_ft['mean_finetune20']*100:5.2f}% frz={e['probes']['mean_frozen_linear']*100:5.2f}% ({summ['total_wall_s']/60:.1f}m)",
        flush=True,
    )


def run_s16_seed(seed: int) -> None:
    paths = {a: s16.seed_root(seed) / "ablation" / f"{a}.json" for a in ARMS}
    if all(p.exists() for p in paths.values()):
        print(f"[s16 H1-Suite Seed {seed}] All {len(ARMS)} arms complete — skipping.", flush=True)
        return

    print(f"\n==================== s16 H=1 DECAY SUITE SEED {seed} ====================", flush=True)
    stream = core.build_dwell_stream(seed=seed, smoke=False)
    with ThreadPoolExecutor(max_workers=8) as pool:
        loader = core.ImageLoader(pool, stream["image_names"])
        evaluator = core.FMPC1Evaluator(pool, stream, smoke=False)
        model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
        initial_plant = core.pack_plant(model, opt, scaler)
        init_h = evaluator.measure_health(model)
        init_p = evaluator.measure_probes(model)
        init_ft = measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000 + seed * 100)
        print(f"[s16 H1-Suite Seed {seed}] Step-0 Frozen DINO finetune20 = {init_ft['mean_finetune20']*100:.2f}%", flush=True)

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

        for a in ARMS:
            execute_arm(
                stream_tag="s16", seed=seed, arm_name=a, out_path=paths[a],
                stream=stream, zref_by_block=zref_by_block, loader=loader, evaluator=evaluator,
                initial_plant=initial_plant, init_h=init_h, init_p=init_p, init_ft=init_ft,
                tau_dedup=tau_dedup, budget_cap=192, probe_every=2,
            )
        del zref_by_block, loader, evaluator, initial_plant
        gc.collect()
        torch.cuda.empty_cache()


def run_p121_seed(seed: int) -> None:
    paths = {a: p5.seed_root(seed) / "ablation" / f"{a}.json" for a in ARMS}
    if all(p.exists() for p in paths.values()):
        print(f"[P121 H1-Suite Seed {seed}] All {len(ARMS)} arms complete — skipping.", flush=True)
        return

    print(f"\n==================== P1.2.1 H=1 DECAY SUITE SEED {seed} ====================", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        design, stream = p5.build_p121_stream_for_seed(pool, seed)
        loader = core.ImageLoader(pool, stream["image_names"], cache_limit=1024)
        evaluator = core.FMPC1Evaluator(pool, stream, smoke=False)
        model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
        initial_plant = core.pack_plant(model, opt, scaler)
        init_h = evaluator.measure_health(model)
        init_p = evaluator.measure_probes(model)
        init_ft = measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000 + seed * 100)
        print(f"[P121 H1-Suite Seed {seed}] Step-0 Frozen DINO finetune20 = {init_ft['mean_finetune20']*100:.2f}%", flush=True)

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

        for a in ARMS:
            execute_arm(
                stream_tag="P121", seed=seed, arm_name=a, out_path=paths[a],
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
    print(f"\nALL 40 H=1 DECAY SUITE RUNS (20x s16 + 20x P1.2.1) COMPLETE in {(perf_counter() - t0)/60:.2f} min ({datetime.now().isoformat(timespec='seconds')})", flush=True)


if __name__ == "__main__":
    main()
