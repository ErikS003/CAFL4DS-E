"""FMPC-1 Runner: Phase 1 (Reference Envelope) and Phase 2 (Macro-Filter Step-Response Controllability).

Usage:
  python run_fmpc1.py --smoke           # ~45s end-to-end verification + cosine/timing calibration
  python run_fmpc1.py --phase 1         # 4 full 16-block reference trajectories (seed 1)
  python run_fmpc1.py --phase 2         # 4 states x 7 macro-filter actions x 2 paired draws = 56 branches
  python run_fmpc1.py --phase all       # Run Phase 1 then Phase 2 (resume-safe)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import fmpc1_core as core


def out_dir(smoke: bool) -> Path:
    return core.OUT_ROOT / ("smoke" if smoke else "seed1")


def summarize_phase1(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute time-averaged and endpoint summaries for a Phase 1 trajectory."""
    health_keys = (
        "backbone_rank",
        "centered_rank",
        "projector_rank",
        "dispersion",
        "margin",
        "soft_retrieval",
        "alignment",
        "neighbors",
        "lidar",
        "cka_drift",
        "regime_margin_mean",
        "regime_margin_min",
    )
    probe_keys = (
        "mean_linear",
        "mean_knn",
        "mean_frozen_linear",
        "scene linear",
        "scene kNN",
        "weather linear",
        "weather kNN",
        "lighting linear",
        "traffic light linear",
        "pedestrian linear",
    )
    valid_rows = [r for r in rows if r["block"] >= 0]
    post_rows = [r for r in rows if r["block"] > 0] or valid_rows
    last = valid_rows[-1]
    return {
        "total_updates": int(last["cum_updates"]),
        "total_train_s": float(last["cum_train_s"]),
        "total_filter_s": float(last["cum_filter_s"]),
        "endpoint_health": {k: float(last["health"][k]) for k in health_keys},
        "time_avg_health": {k: float(np.mean([r["health"][k] for r in post_rows])) for k in health_keys},
        "endpoint_probes": {k: float(last["probes"][k]) for k in probe_keys if k in last["probes"]},
        "time_avg_probes": {
            k: float(np.mean([r["probes"][k] for r in post_rows if k in r["probes"]]))
            for k in probe_keys
            if k in last["probes"]
        },
        "endpoint_buffer": last["buffer"],
    }


def run_inline_fork_branches(
    fname: str,
    blk_info: dict[str, Any],
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    fork_plant: dict[str, Any],
    fork_buf: core.StreamingFilterBuffer,
    pre_h: dict[str, Any],
    pre_p: dict[str, Any],
    loader: core.ImageLoader,
    evaluator: core.FMPC1Evaluator,
    ref_origin_imgs: torch.Tensor,
    root: Path,
    *,
    smoke: bool = False,
) -> list[dict[str, Any]]:
    """Run all 7 macro-filter actions x 2 paired draws in-memory from a fork state (zero disk checkpoints)."""
    out_p2 = root / "phase2"
    out_p2.mkdir(parents=True, exist_ok=True)
    k = int(blk_info["block"])
    action_names = list(core.MACRO_ACTIONS.keys())
    draws = [0, 1]
    records: list[dict[str, Any]] = []

    print(
        f"  [Phase 2 Inline] Fork '{fname}' (block {k}, G{blk_info['regime']} {blk_info['mode']}) | "
        f"pre rank={pre_h['backbone_rank']:.2f} margin={pre_h['margin']:.4f} lidar={pre_h['lidar']:.2f} "
        f"nbr={pre_h['neighbors']:.3f} regMin={pre_h['regime_margin_min']:.4f}",
        flush=True,
    )

    for aname in action_names:
        action = dict(core.MACRO_ACTIONS[aname])
        if smoke:
            action["updates"] = min(action["updates"], 3 if action["updates"] > 8 else (1 if action["updates"] > 0 else 0))
        pair: list[dict[str, Any]] = []
        for draw in draws:
            rec_path = out_p2 / f"branch-{fname}-{aname}-d{draw}.json"
            if rec_path.exists():
                rec = core.read_json(rec_path)
                pair.append(rec)
                records.append(rec)
                continue

            core.restore_plant(fork_plant, model, opt, scaler)
            buf = fork_buf.clone()
            step_log = core.execute_macro_block(
                model,
                opt,
                scaler,
                buf,
                loader,
                blk_info,
                action,
                ref_origin_imgs,
                aug_seed_base=900_000 + k * 10_000 + draw * 1000,
                select_seed=950_000 + k * 10_000 + draw * 1000,
            )
            post_h = evaluator.measure_health(model)
            post_p = evaluator.measure_probes(model)

            delta_h = {
                key: float(post_h[key] - pre_h[key])
                for key in (
                    "backbone_rank",
                    "centered_rank",
                    "projector_rank",
                    "dispersion",
                    "margin",
                    "soft_retrieval",
                    "alignment",
                    "neighbors",
                    "lidar",
                    "cka_drift",
                    "regime_margin_mean",
                    "regime_margin_min",
                )
            }
            delta_h["current_regime_margin"] = float(
                post_h["regime_margins"][str(blk_info["regime"])] - pre_h["regime_margins"][str(blk_info["regime"])]
            )
            hist_regs = [g for g in ("0", "1", "2", "3") if int(g) != int(blk_info["regime"])]
            delta_h["other_regime_margin"] = float(
                np.mean([post_h["regime_margins"][g] - pre_h["regime_margins"][g] for g in hist_regs])
            )
            delta_p = {
                key: float(post_p[key] - pre_p[key])
                for key in (
                    "mean_linear",
                    "mean_knn",
                    "mean_frozen_linear",
                    "scene linear",
                    "scene kNN",
                    "weather linear",
                    "weather kNN",
                    "traffic light linear",
                )
                if key in post_p and key in pre_p
            }

            rec = {
                "fork": fname,
                "block": k,
                "regime": blk_info["regime"],
                "mode": blk_info["mode"],
                "action_name": aname,
                "action": action,
                "draw": draw,
                "telemetry": step_log["telemetry"],
                "ingest": step_log["ingest"],
                "buffer": step_log["buffer"],
                "pre_health": pre_h,
                "post_health": post_h,
                "delta_health": delta_h,
                "pre_probes": pre_p,
                "post_probes": post_p,
                "delta_probes": delta_p,
                "seconds_train": step_log["seconds_train"],
                "seconds_filter": step_log["seconds_filter"],
            }
            core.atomic_json(rec_path, rec)
            pair.append(rec)
            records.append(rec)

        dh = lambda key: np.mean([r["delta_health"][key] for r in pair])
        dp = lambda key: np.mean([r["delta_probes"][key] for r in pair])
        print(
            f"    {aname:<15} | dRank={dh('backbone_rank'):+6.2f} dMargin={dh('margin'):+.4f} "
            f"dCurReg={dh('current_regime_margin'):+.4f} dOthReg={dh('other_regime_margin'):+.4f} "
            f"dLiDAR={dh('lidar'):+6.2f} dNbr={dh('neighbors'):+.3f} bufH={np.mean([r['buffer']['regime_entropy'] for r in pair]):.3f} | "
            f"dLin={dp('mean_linear')*100:+.2f}pp dKNN={dp('mean_knn')*100:+.2f}pp",
            flush=True,
        )

    # Restore exact pre-fork state so the parent Phase 1 trajectory continues undisturbed.
    core.restore_plant(fork_plant, model, opt, scaler)
    return records


def run_phase1_arm(
    arm_name: str,
    action_fn,
    stream: dict[str, Any],
    loader: core.ImageLoader,
    evaluator: core.FMPC1Evaluator,
    anchors: torch.Tensor,
    ref_origin_imgs: torch.Tensor,
    initial_plant: dict[str, Any],
    initial_health: dict[str, Any],
    initial_probes: dict[str, Any],
    root: Path,
    *,
    dedup_threshold: float,
    inline_phase2_forks: dict[str, int] | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    result_path = root / "phase1" / f"{arm_name}.json"
    need_forks = inline_phase2_forks or {}
    out_p2 = root / "phase2"
    p2_complete = all(
        (out_p2 / f"branch-{fname}-{aname}-d{draw}.json").exists()
        for fname in need_forks
        for aname in core.MACRO_ACTIONS
        for draw in (0, 1)
    )
    if result_path.exists() and p2_complete:
        print(f"[Phase 1] Skipping completed arm: {arm_name}", flush=True)
        return core.read_json(result_path)

    print(f"\n[Phase 1] Running arm: {arm_name}", flush=True)
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(initial_plant, model, opt, scaler)
    buf = core.StreamingFilterBuffer(
        capacity=core.BUFFER_CAPACITY,
        mode="uniform",
        centroids=anchors,
        dedup_threshold=dedup_threshold,
        seed=202601,
    )

    rows: list[dict[str, Any]] = [
        {
            "block": 0,
            "regime": -1,
            "mode": "init",
            "cum_updates": 0,
            "cum_train_s": 0.0,
            "cum_filter_s": 0.0,
            "health": initial_health,
            "probes": initial_probes,
            "buffer": buf.diagnostics(),
        }
    ]

    cum_updates = 0
    cum_train_s = 0.0
    cum_filter_s = 0.0
    probe_every = 1 if smoke else 2
    fork_by_block = {blk: fname for fname, blk in need_forks.items()}

    for blk_info in stream["blocks"]:
        k = int(blk_info["block"])
        if k in fork_by_block:
            fname = fork_by_block[k]
            h_pre = evaluator.measure_health(model)
            p_pre = evaluator.measure_probes(model)
            fork_plant = core.pack_plant(model, opt, scaler)
            fork_buf = buf.clone()
            run_inline_fork_branches(
                fname,
                blk_info,
                model,
                opt,
                scaler,
                fork_plant,
                fork_buf,
                h_pre,
                p_pre,
                loader,
                evaluator,
                ref_origin_imgs,
                root,
                smoke=smoke,
            )
            buf = fork_buf
            del fork_plant

        action = action_fn(k, blk_info)
        step_log = core.execute_macro_block(
            model,
            opt,
            scaler,
            buf,
            loader,
            blk_info,
            action,
            ref_origin_imgs,
            aug_seed_base=500_000 + k * 1000,
            select_seed=600_000 + k * 1000,
        )
        cum_updates += step_log["updates"]
        cum_train_s += step_log["seconds_train"]
        cum_filter_s += step_log["seconds_filter"]

        t_m0 = perf_counter()
        h_now = evaluator.measure_health(model)
        t_mon = perf_counter() - t_m0

        do_probe = ((k + 1) % probe_every == 0) or (k == len(stream["blocks"]) - 1)
        p_now = evaluator.measure_probes(model) if do_probe else rows[-1]["probes"]

        row = {
            "block": k + 1,
            "regime": blk_info["regime"],
            "mode": blk_info["mode"],
            "action": step_log["action"],
            "updates": step_log["updates"],
            "cum_updates": cum_updates,
            "cum_train_s": cum_train_s,
            "cum_filter_s": cum_filter_s,
            "monitor_s": t_mon,
            "mean_loss": step_log["mean_loss"],
            "telemetry": step_log["telemetry"],
            "ingest": step_log["ingest"],
            "buffer": step_log["buffer"],
            "health": h_now,
            "probes": p_now,
            "probes_fresh": do_probe,
        }
        rows.append(row)
        print(
            f"  blk {k:02d} (G{blk_info['regime']} {blk_info['mode']:<5}) upd={step_log['updates']:2d} (cum={cum_updates:3d}) | "
            f"nov={step_log['telemetry']['incoming_novelty']:.3f} red={step_log['telemetry']['within_block_redundancy']:.3f} | "
            f"rank={h_now['backbone_rank']:5.2f} margin={h_now['margin']:.4f} lidar={h_now['lidar']:5.2f} nbr={h_now['neighbors']:.3f} "
            f"regMin={h_now['regime_margin_min']:.4f} | lin={p_now['mean_linear']:.3f} knn={p_now['mean_knn']:.3f}",
            flush=True,
        )

    del model, opt, scaler
    torch.cuda.empty_cache()

    payload = {
        "arm": arm_name,
        "summary": summarize_phase1(rows),
        "rows": rows,
    }
    core.atomic_json(result_path, payload)
    return payload


def summarize_saved_phase2(root: Path) -> dict[str, Any]:
    """Load all saved Phase 2 JSON branch receipts and compute SNR + State x Action summary."""
    out_p2 = root / "phase2"
    all_records = [core.read_json(p) for p in sorted(out_p2.glob("branch-*.json"))]
    summary = analyze_phase2(all_records)
    core.atomic_json(root / "phase2_summary.json", summary)
    return summary


def analyze_phase2(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute controllability SNR across draws and Dwell-vs-Shift State x Action interactions."""
    forks = sorted({r["fork"] for r in records})
    actions = list(core.MACRO_ACTIONS.keys())
    metrics = [
        "backbone_rank",
        "centered_rank",
        "margin",
        "current_regime_margin",
        "other_regime_margin",
        "regime_margin_min",
        "lidar",
        "neighbors",
    ]
    probe_metrics = ["mean_linear", "mean_knn", "mean_frozen_linear"]

    by_fa: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        by_fa.setdefault((r["fork"], r["action_name"]), []).append(r)

    snr_report: dict[str, Any] = {}
    for m in metrics + probe_metrics:
        is_probe = m in probe_metrics
        key = "delta_probes" if is_probe else "delta_health"
        snrs = []
        sign_agrees = []
        action_spreads = []
        for f in forks:
            means = []
            for a in actions:
                if a == "hold":
                    continue
                vals = [r[key][m] for r in by_fa[(f, a)]]
                mu = float(np.mean(vals))
                sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                means.append(mu)
                if sd > 1e-12:
                    snrs.append(abs(mu) / sd)
                sign_agrees.append(1.0 if (vals[0] * vals[-1] > 0) else 0.0)
            action_spreads.append(float(max(means) - min(means)))
        snr_report[m] = {
            "median_snr": float(np.median(snrs)) if snrs else 0.0,
            "sign_agreement": float(np.mean(sign_agrees)) if sign_agrees else 0.0,
            "mean_action_span": float(np.mean(action_spreads)),
        }

    dwell_forks = [f for f in forks if "dwell" in f]
    shift_forks = [f for f in forks if "shift" in f]
    interactions: dict[str, Any] = {}
    if dwell_forks and shift_forks:
        for m in metrics + probe_metrics:
            is_probe = m in probe_metrics
            key = "delta_probes" if is_probe else "delta_health"
            def _mean_for(f_list, act):
                return float(np.mean([r[key][m] for f in f_list for r in by_fa[(f, act)]]))
            shift_hi = _mean_for(shift_forks, "high_cov_rep50")
            dwell_hi = _mean_for(dwell_forks, "high_cov_rep50")
            shift_cur = _mean_for(shift_forks, "high_curr")
            dwell_cur = _mean_for(dwell_forks, "high_curr")
            interactions[m] = {
                "dwell_high_curr": dwell_cur,
                "shift_high_curr": shift_cur,
                "dwell_high_cov_rep50": dwell_hi,
                "shift_high_cov_rep50": shift_hi,
                "interaction_shift_minus_dwell_cov_rep50": shift_hi - dwell_hi,
                "replay_protection_on_dwell": dwell_hi - dwell_cur,
                "replay_protection_on_shift": shift_hi - shift_cur,
            }

    return {"snr": snr_report, "dwell_vs_shift_interactions": interactions, "n_records": len(records)}


def calibrate_dedup_threshold(
    model: torch.nn.Module,
    loader: core.ImageLoader,
    stream: dict[str, Any],
    ref_origin_imgs: torch.Tensor,
) -> dict[str, float]:
    """Label-free calibration of centered cosine dedup threshold strictly from fresh block 0."""
    ref_mean = core.embed_uint8(model, ref_origin_imgs).mean(dim=0)
    b0_ids = [i for b in stream["blocks"][0]["batches"] for i in b]
    b0_imgs = loader.decode_uint8(b0_ids)
    z0 = core.center_normalize(core.embed_uint8(model, b0_imgs), ref_mean)
    sim0 = z0 @ z0.T
    sim0.fill_diagonal_(-1.0)
    nn0 = sim0.amax(dim=1).numpy()

    p95 = float(np.percentile(nn0, 95))
    p99 = float(np.percentile(nn0, 99))
    # Set dedup threshold strictly from fresh block 0 (p99 + small margin so >=99% of fresh frames pass).
    thresh = float(min(0.95, p99 + 0.03))

    # Diagnostic check on block 1 (dwell) to verify separation exists physically.
    b1 = stream["blocks"][1]
    b1_imgs = torch.cat(
        [
            loader.decode_uint8(ids, jitter=jit, seed=20260000 + 1000 + bi)
            for bi, (ids, jit) in enumerate(zip(b1["batches"], b1["jittered"], strict=True))
        ],
        dim=0,
    )
    z1 = core.center_normalize(core.embed_uint8(model, b1_imgs), ref_mean)
    sim1 = z1 @ z1.T
    sim1.fill_diagonal_(-1.0)
    nn1 = sim1.amax(dim=1).numpy()

    return {
        "fresh_b0_nn_mean": float(nn0.mean()),
        "fresh_b0_nn_p95": p95,
        "fresh_b0_nn_p99": p99,
        "dwell_b1_nn_mean": float(nn1.mean()),
        "dwell_b1_nn_p50": float(np.median(nn1)),
        "dwell_b1_frac_above_thresh": float((nn1 > thresh).mean()),
        "chosen_dedup_threshold": thresh,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Fast ~45s verification run")
    parser.add_argument("--phase", choices=("1", "2", "all"), default="all")
    args = parser.parse_args()
    run_seed1(args.phase, args.smoke)


def run_seed1(phase: str, smoke: bool = False, *, accept_all_only: bool = False) -> None:
    core.set_determinism()
    torch.set_num_threads(2)
    root = out_dir(smoke)
    root.mkdir(parents=True, exist_ok=True)

    t_start = perf_counter()
    stream = core.build_dwell_stream(seed=1, smoke=smoke)
    core.atomic_json(root / "stream_meta.json", {k: v for k, v in stream.items() if k not in ("image_names", "blocks")})

    with ThreadPoolExecutor(max_workers=8) as pool:
        loader = core.ImageLoader(pool, stream["image_names"])
        evaluator = core.FMPC1Evaluator(pool, stream, smoke=smoke)

        # Build step-0 initial plant and reference readouts.
        model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
        initial_plant = core.pack_plant(model, opt, scaler)
        anchors, ref_origin_imgs = core.fit_warm_anchors(model, loader, stream)
        torch.save({"anchors": anchors, "ref_origin_imgs": ref_origin_imgs}, root / "anchors.pt")

        cal = calibrate_dedup_threshold(model, loader, stream, ref_origin_imgs)
        print(f"[Calibration] {cal}", flush=True)
        core.atomic_json(root / "calibration.json", cal)

        t_h0 = perf_counter()
        init_h = evaluator.measure_health(model)
        t_h = perf_counter() - t_h0
        t_p0 = perf_counter()
        init_p = evaluator.measure_probes(model)
        t_p = perf_counter() - t_p0
        print(
            f"[Step 0 Frozen] health ({t_h:.1f}s): rank={init_h['backbone_rank']:.2f} "
            f"margin={init_h['margin']:.4f} lidar={init_h['lidar']:.2f} regMin={init_h['regime_margin_min']:.4f} | "
            f"probes ({t_p:.1f}s): mean_lin={init_p['mean_linear']:.4f} mean_knn={init_p['mean_knn']:.4f}",
            flush=True,
        )
        del model, opt, scaler
        torch.cuda.empty_cache()

        dedup_thresh = cal["chosen_dedup_threshold"]
        b_full = stream["batches_per_block"]
        b_unif = 2 if smoke else 12  # 12/32 = 37.5% -> 192 total updates across 16 blocks

        if phase in ("1", "all"):
            fork_map = {k: v for k, v in core.PHASE2_FORK_BLOCKS.items() if v < len(stream["blocks"])}
            # Arm 1: Accept-All (no replay, 512 updates)
            run_phase1_arm(
                "accept_all",
                lambda k, bi: {"updates": b_full, "replay": 0.0, "filter": "uniform", "alpha": 0.5},
                stream,
                loader,
                evaluator,
                anchors,
                ref_origin_imgs,
                initial_plant,
                init_h,
                init_p,
                root,
                dedup_threshold=dedup_thresh,
                smoke=smoke,
            )
            if accept_all_only:
                return
            # Arm 2: Uniform-Budget (no replay, 192 updates) -- runs Phase 2 inline in RAM at fork blocks!
            run_phase1_arm(
                "uniform_noreplay",
                lambda k, bi: {"updates": b_unif, "replay": 0.0, "filter": "uniform", "alpha": 0.5},
                stream,
                loader,
                evaluator,
                anchors,
                ref_origin_imgs,
                initial_plant,
                init_h,
                init_p,
                root,
                dedup_threshold=dedup_thresh,
                inline_phase2_forks=fork_map if phase in ("2", "all") else None,
                smoke=smoke,
            )
            # Arm 3: Uniform-Budget + Uniform-Reservoir Replay 50% (192 updates)
            run_phase1_arm(
                "uniform_replay50",
                lambda k, bi: {"updates": b_unif, "replay": 0.50, "filter": "uniform", "alpha": 0.5},
                stream,
                loader,
                evaluator,
                anchors,
                ref_origin_imgs,
                initial_plant,
                init_h,
                init_p,
                root,
                dedup_threshold=dedup_thresh,
                smoke=smoke,
            )
            # Arm 4: Open-Loop Fixed-Schedule + Coverage-Dedup Filter + Replay 50% (192 updates)
            run_phase1_arm(
                "openloop_covfilter_replay50",
                lambda k, bi: {"updates": b_unif, "replay": 0.50, "filter": "cov_dedup", "alpha": 0.5},
                stream,
                loader,
                evaluator,
                anchors,
                ref_origin_imgs,
                initial_plant,
                init_h,
                init_p,
                root,
                dedup_threshold=dedup_thresh,
                smoke=smoke,
            )

        if phase in ("2", "all"):
            p2 = summarize_saved_phase2(root)
            print("\n=== Phase 2 Controllability SNR Summary ===", flush=True)
            for m, vals in p2["snr"].items():
                print(
                    f"  {m:<22} | median_SNR={vals['median_snr']:6.2f} | "
                    f"sign_agree={vals['sign_agreement']*100:5.1f}% | mean_span={vals['mean_action_span']:.4f}",
                    flush=True,
                )
            print("\n=== Phase 2 Dwell vs Shift Interactions ===", flush=True)
            for m, vals in p2["dwell_vs_shift_interactions"].items():
                print(
                    f"  {m:<22} | dwell_cur={vals['dwell_high_curr']:+.4f} shift_cur={vals['shift_high_curr']:+.4f} | "
                    f"dwell_cov50={vals['dwell_high_cov_rep50']:+.4f} shift_cov50={vals['shift_high_cov_rep50']:+.4f} | "
                    f"int={vals['interaction_shift_minus_dwell_cov_rep50']:+.4f}",
                    flush=True,
                )

    print(f"\nDone in {(perf_counter() - t_start)/60:.2f} min ({datetime.now().isoformat(timespec='seconds')})", flush=True)


if __name__ == "__main__":
    main()
