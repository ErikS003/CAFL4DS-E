"""One-seed s16 and P1.2.1 block, reference, and health-efficiency sweeps on edgelab."""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(setting, "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent
sys.path.insert(0, str(RESEARCH))
import fmpc1_core as core
import run_fmpc2 as buffers
import run_fmpc3_p121_5seed as scoring
import run_fmpc3_s16_5seed as s16
import run_h1_3metric_5seed as endpoint
import run_t4_final_consolidation_5seed as final
import run_t4_overnight_ablations_abc as ablations

SEED = 1
K_REF = 1024
M_REF = 128
SIZES = (256, 512, 1024, 2048, 4096)
SUBSAMPLES = (16, 32, 64, 128, 256, 1024)
HEALTH = {"A": (1.0, 1), "B": (0.50, 1), "C": (0.25, 1), "D": (1.0, 2), "E": (1.0, 4)}
GRID = (0, 4, 8, 12, 16, 24, 32)
RESULTS = core.OUT_ROOT / "overnight_sweeps"
STREAMS = {"s16": ("s16", 16, 2), "p121": ("P121", 55, 5)}


def action_grid(k):
    return tuple(a * k // K_REF for a in GRID)


def archive_runs(stream):
    tag, count, _ = STREAMS[stream]
    archive = ROOT / "results/t4_final_5seed/ablations_abc" / f"{stream}_s1"
    archives = {}
    for arm in ("R4", "R5"):
        path = archive / f"{arm.lower()}_nosat_c0p75.json"
        run = core.read_json(path)
        if (run["stream"], run["seed"], run["compute_cost"], run["subsample_m"], run["use_sat_scale"], run["cold_start"],
            run["use_health"], len(run["rows"])) != (tag, SEED, 0.75, M_REF, False, False, arm == "R5", count+1):
            raise ValueError(f"Archived arm is incompatible: {path}")
        archives[arm] = (path, run)
    return archives


def load_stream(stream):
    if stream == "s16":
        return core.build_dwell_stream(seed=SEED, smoke=False)
    return core.read_json(core.OUT_ROOT / "p121-seed1/stream.json")


def archived_boundaries(stream):
    return [0, *accumulate(sum(map(len, b["batches"])) for b in stream["blocks"])]


def make_layout(stream, k):
    original = archived_boundaries(stream)
    boundaries = original if k == K_REF else [*range(0, original[-1], k), original[-1]]
    layout = []
    for start, stop in zip(boundaries, boundaries[1:]):
        parts = {str(i+1): min(stop, hi) - max(start, lo)
                 for i, (lo, hi) in enumerate(zip(original, original[1:])) if min(stop, hi) > max(start, lo)}
        dominant = stream["blocks"][int(max(parts, key=parts.get))-1]
        cap = len(dominant["batches"]) if k == K_REF else (stop-start+31)//32
        layout.append((start, stop, cap, parts, dominant["regime"]))
    return layout


def sample_orders(k, layout):
    if k == K_REF:
        original = np.random.default_rng(777_000 + M_REF + 17 * SEED)
        extra = np.random.default_rng(923_154)
        orders = []
        for start, stop, *_ in layout:
            n = stop-start
            anchor = original.choice(n, size=min(n, M_REF), replace=False)
            others = np.setdiff1d(np.arange(n), anchor, assume_unique=True)
            orders.append(np.concatenate([anchor, extra.permutation(others)]))
        return orders
    rng = np.random.default_rng(777_000 + k // 8 + 17 * SEED)
    return [rng.choice(stop-start, size=(stop-start+7)//8, replace=False) for start, stop, *_ in layout]


def feature_blocks(z, k, m, layout):
    orders = sample_orders(k, layout)
    selected = [(order[:m], z[start:stop][order[:m]]) for (start, stop, *_), order in zip(layout, orders, strict=True)]
    center = selected[0][1].mean(dim=0)
    values = [(ids, core.center_normalize(feats, center)) for ids, feats in selected]
    gram = values[0][1] @ values[0][1].T
    gram.fill_diagonal_(-1.0)
    tau = (float(np.percentile(gram.amax(dim=1).numpy(), 99)) + 1) / 2
    return values, tau


def timed_embedding(model, imgs):
    torch.cuda.synchronize()
    started = perf_counter()
    feats = core.embed_uint8(model, imgs, batch_size=32)
    torch.cuda.synchronize()
    return feats, perf_counter() - started


def cache_embeddings(model, images, signature, output):
    cache = output / "frozen_reference.npz"
    metadata = output / "frozen_reference_receipt.json"
    if cache.exists() and metadata.exists() and core.read_json(metadata)["signature"] == signature:
        with np.load(cache, allow_pickle=False) as data:
            z = torch.from_numpy(data["z_ref"])
        if tuple(z.shape) != (len(images), 768) or z.dtype != torch.float32:
            raise ValueError(f"Unexpected frozen-reference cache shape at {cache}")
        print(f"Reused {len(z)} frozen embeddings", flush=True)
        return z
    parts = [timed_embedding(model, x) for x in images.split(K_REF)]
    z = torch.cat([x[0] for x in parts], dim=0).float()
    stage = cache.with_suffix(".tmp")
    with stage.open("wb") as handle:
        np.savez(handle, z_ref=z.numpy())
    stage.replace(cache)
    core.atomic_json(metadata, {"signature": signature, "frames": len(z), "device": torch.cuda.get_device_name(),
                               "seconds": sum(x[1] for x in parts)})
    print(f"Cached {len(z)} frozen embeddings", flush=True)
    return z


class HealthProbe:
    def __init__(self, evaluator, fraction, reference_rank):
        self.evaluator = evaluator
        self.full_rank = reference_rank
        self.start_rank = reference_rank if fraction == 1 else None
        if fraction == 1:
            return
        self.evaluator = copy.copy(evaluator)
        rng = np.random.default_rng(172_801)
        order = rng.permutation(len(evaluator.audit_imgs))
        indices = order[:round(len(order)*fraction)]
        self.evaluator.audit_imgs = evaluator.audit_imgs[indices]
        self.evaluator.audit_views = [views[indices] for views in evaluator.audit_views]
        self.evaluator.regime_views = {}
        for group, views in evaluator.regime_views.items():
            order = rng.permutation(len(views[0]))
            ids = order[:round(len(order)*fraction)]
            self.evaluator.regime_views[group] = tuple(x[ids] for x in views)
        self.evaluator.ref_audit_plain = None
        self.evaluator.ref_neighbors = None

    def measure(self, model):
        metrics = self.evaluator.measure_health(model)
        if self.evaluator.audit_imgs.shape[0] != 128:
            raw_rank = metrics["centered_rank"]
            if self.start_rank is None:
                self.start_rank = raw_rank
            metrics["raw_centered_rank"] = raw_rank
            metrics["centered_rank"] = self.full_rank * raw_rank / self.start_rank
        return metrics


def telemetry_audit(z, original, profiles, archived_r4, output, buffer_seed):
    layout = make_layout(original, K_REF)
    orders = sample_orders(K_REF, layout)
    first_end = layout[0][1]
    center = z[:first_end].mean(dim=0)
    z = core.center_normalize(z, center)
    gram = z[:first_end] @ z[:first_end].T
    gram.fill_diagonal_(-1.0)
    tau = (float(np.percentile(gram.amax(dim=1).numpy(), 99)) + 1) / 2
    bank = buffers.DedupReservoirBuffer(dedup_threshold=tau, seed=buffer_seed)
    diagnostic = []
    for k, block in enumerate(original["blocks"]):
        start, stop, *_ = layout[k]
        ref = z[start:stop]
        readings = {}
        for m in SUBSAMPLES:
            _, telem, measured = scoring.score_from_cached_zref(ref[orders[k][:m]], bank)
            readings[str(m)] = {**telem, "score_s": measured}
        diagnostic.append({"block": k+1, "mode": block["mode"], "bank_size": len(bank.images), "scores": readings})
        u = archived_r4["rows"][k+1]["updates"]
        if k and len(bank.images) >= 8:
            for _ in range(u):
                bank.rng.choice(len(bank.images), size=16, replace=len(bank.images) < 16)
        bank.ingest_block(torch.zeros((M_REF, 1), dtype=torch.uint8), ref[orders[k][:M_REF]], block["regime"])
    comparisons = {}
    for m in SUBSAMPLES:
        metrics = {}
        for metric in ("incoming_novelty", "within_block_redundancy", "non_dup_frac", "frac_above_dedup", "info_density"):
            a = np.array([b["scores"][str(m)][metric] for b in diagnostic])
            b = np.array([b["scores"][str(K_REF)][metric] for b in diagnostic])
            r = float(np.corrcoef(a, b)[0, 1]) if np.std(a) and np.std(b) else None
            metrics[metric] = {"mae": float(np.abs(a-b).mean()), "pearson_r": r}
        comparisons[str(m)] = metrics
    core.atomic_json(output / "telemetry_audit.json", {"device": torch.cuda.get_device_name(),
                     "common_reference": "full first block center and threshold; common bank uses M128 admissions and archived R4 action counts",
                     "blocks": diagnostic, "against_m1024": comparisons, "embedding_seconds": profiles})


def refit_observed_interval(controller, history, pre, post):
    n = len(history)
    x = np.mean([controller._featurize(pre, telemetry, action) for telemetry, action in history], axis=0)
    real = {key: (post[key] - pre[key]) / n for key in controller.TARGETS}
    pred = {key: float(x @ controller.models[key]) for key in controller.TARGETS}
    controller.weights = [controller.decay * w for w in controller.weights] + [1.5]
    controller.X_hist.append(x)
    for key in controller.TARGETS:
        controller.Y_hist[key].append(real[key])
    controller._refit()
    return {"span_active_blocks": n, "observed_delta_per_active_block": real, "forecast_delta_per_active_block": pred}


def run_arm(name, arm, k, m, fraction, period, context):
    path = context["output"] / f"{name}.json"
    layout = context["layouts"][k]
    cfg = {"arm": arm, "block_size": k, "M": m, "probe_fraction": fraction, "active_probe_period": period,
           "c": 0.75, "actions": list(action_grid(k)), "seed": SEED}
    if path.exists():
        previous = core.read_json(path)
        if previous["config"] != cfg or previous["source_signature"] != context["signature"] or len(previous["rows"]) != len(layout)+1:
            raise ValueError(f"Incompatible saved arm: {path}")
        print(f"Reused {name}", flush=True)
        return previous

    print(f"Running {name}: {cfg}", flush=True)
    t0 = perf_counter()
    images, evaluator, initial = (context[key] for key in ("images", "evaluator", "initial"))
    init_health, probes, init_ft = initial
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(context["plant"], model, opt, scaler)
    health = audit_health = init_health
    guided = arm == "R5"
    probe = HealthProbe(evaluator, fraction, init_health["centered_rank"]) if guided else None
    if guided and fraction != 1:
        health = probe.measure(model)
    controller = ablations.AblationConsolidatedMPC(health, final.CAL_DIR, use_health=guided, use_sat_scale=False,
                                                  compute_cost=0.75, action_updates=action_grid(k))
    features, tau = context["features"][(k, m)]
    bank = buffers.DedupReservoirBuffer(dedup_threshold=tau, seed=context["buffer_seed"])
    total = active = last_audit_updates = health_reads = 0
    history = []
    rows = [{"block": 0, "arrivals": 0, "updates": 0, "cum_updates": 0, "health": health, "audit_health": audit_health, "probes": probes}]
    timing = dict.fromkeys(("train_s", "controller_s", "filter_s", "policy_probe_s", "audit_geometry_s", "downstream_probe_s", "ft20_s"), 0.0)
    for i, ((start, stop, cap, regimes, primary), (idx, ref)) in enumerate(zip(layout, features, strict=True)):
        scores, telem, score_s = scoring.score_from_cached_zref(ref, bank)
        action, info = controller.plan(i, health, telem, len(bank.images))
        timing["controller_s"] += info["mpc_seconds"]
        taken = final.execute_subsampled_block(model, opt, scaler, bank, None, cap, images[start:stop], idx, ref,
                  scores, primary, n_steps=action["updates"], replay_ratio=action["replay"],
                  aug_seed_base=context["aug_seed"] + i*1000, select_seed=context["aug_seed"] + 100_000 + i*1000, use_priority=True)
        u = taken["updates"]
        total += u
        timing["train_s"] += taken["seconds_train"]
        timing["filter_s"] += score_s + taken["seconds_ingest"]
        measured, transition = False, None
        if guided and u:
            active += 1
            history.append((telem, u))
            if active % period == 0:
                start_probe = perf_counter()
                next_health = probe.measure(model)
                timing["policy_probe_s"] += perf_counter() - start_probe
                health_reads += 1
                measured = True
                if period == 1:
                    transition = controller.observe_transition(health, telem, u, next_health)
                else:
                    transition = refit_observed_interval(controller, history, health, next_health)
                history.clear()
                health = next_health
        probe_checkpoint = any(start < boundary <= stop for boundary in context["checkpoints"])
        if probe_checkpoint and total != last_audit_updates:
            if measured and fraction == 1:
                audit_health = health
            else:
                start_probe = perf_counter()
                audit_health = evaluator.measure_health(model)
                timing["audit_geometry_s"] += perf_counter() - start_probe
            start_probe = perf_counter()
            probes = evaluator.measure_probes(model)
            timing["downstream_probe_s"] += perf_counter() - start_probe
            last_audit_updates = total
        rows.append({"block": i+1, "arrivals": stop, "source_blocks": regimes, "M_actual": len(idx), "update_cap": cap,
                     "updates": u, "cum_updates": total,
                     "telemetry": telem, "action": action, "mpc_info": info, "feedback_measured": measured,
                     "health": health, "audit_health": audit_health, "transition": transition, "probes": probes,
                     "probes_fresh": probe_checkpoint, "mean_loss": taken["mean_loss"], "buffer": taken["buffer"]})
    started = perf_counter()
    ft = endpoint.measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000+100*SEED) if total else init_ft
    timing["ft20_s"] = perf_counter() - started
    timing["wall_s"] = perf_counter() - t0
    result = {"name": name, "config": cfg, "source_signature": context["signature"], "GPU": torch.cuda.get_device_name(),
              "update_count": total, "policy_probe_count": health_reads, "audit": audit_health,
              "endpoint": probes, "endpoint_finetune20": ft, "initial_finetune20": init_ft, "timing": timing, "rows": rows}
    core.atomic_json(path, result)
    print(f"Done {name}: {total} updates, FT20 {100*ft['mean_finetune20']:.2f}%, {health_reads} online probes, {timing['wall_s']/60:.1f} min", flush=True)
    del model, opt, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return result


def summarize(new, archives, output, stream):
    lines = [f"# Overnight {stream} sensitivity sweeps", "", "All arms use seed 1 and c=0.75. Archived R4/R5 arms provide the K=1,024/M=128 baseline.", "",
             "| Arm | K | M | Updates | Online health probes | FT20 | kNN | Linear | CKA drift | cRank |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, (_, rec) in archives.items():
        e = rec["rows"][-1]
        n = sum(r["updates"] > 0 for r in rec["rows"][1:]) if arm == "R5" else 0
        lines.append(f"| Archived {arm} | 1024 | 128 | {e['cum_updates']} | {n} | {100*rec['summary']['mean_finetune20']:.2f}% | {100*e['probes']['mean_knn']:.2f}% | {100*e['probes']['mean_linear']:.2f}% | {e['health']['cka_drift']:.4f} | {e['health']['centered_rank']:.1f} |")
    for rec in new:
        cfg = rec["config"]
        ft, e, h = rec["endpoint_finetune20"], rec["endpoint"], rec["audit"]
        lines.append(f"| {rec['name']} | {cfg['block_size']} | {cfg['M']} | {rec['update_count']} | {rec['policy_probe_count']} | {100*ft['mean_finetune20']:.2f}% | {100*e['mean_knn']:.2f}% | {100*e['mean_linear']:.2f}% | {h['cka_drift']:.4f} | {h['centered_rank']:.1f} |")
    lines += ["", "Online probe timing is recorded separately from held-out audits. See the same-device probe profiles and fixed-buffer telemetry audit in JSON."]
    stage = output / "summary.tmp"
    stage.write_text("\n".join(lines) + "\n", encoding="utf-8")
    stage.replace(output / "summary.md")


def preflight():
    expected = ((0, 1, 2, 3, 4, 6, 8), (0, 2, 4, 6, 8, 12, 16), GRID,
                (0, 8, 16, 24, 32, 48, 64), (0, 16, 32, 48, 64, 96, 128))
    assert tuple(action_grid(k) for k in SIZES) == expected
    for tag in STREAMS:
        stream = load_stream(tag)
        n = archived_boundaries(stream)[-1]
        assert n == (16_384 if tag == "s16" else 55_615)
        for k in SIZES:
            layout = make_layout(stream, k)
            assert layout[0][0] == 0 and layout[-1][1] == n
            assert all(a[1] == b[0] for a, b in zip(layout, layout[1:]))
            assert all(0 < stop-start <= k and sum(parts.values()) == stop-start for start, stop, _, parts, _ in layout)
        baseline = make_layout(stream, K_REF)
        rng = np.random.default_rng(777_000 + M_REF + 17 * SEED)
        for (start, stop, *_), order in zip(baseline, sample_orders(K_REF, baseline), strict=True):
            assert np.array_equal(order[:M_REF], rng.choice(stop-start, size=M_REF, replace=False))
            assert len(np.unique(order)) == stop-start
        for _, run in archive_runs(tag).values():
            assert run["rows"][-1]["block"] == len(baseline)
        print(f"Preflight passed: {tag}, {n:,} arrivals, archived R4/R5, five grids and exact M128 anchors", flush=True)


def run_stream(tag, checkpoint_sha):
    label = "P1.2.1" if tag == "p121" else tag
    output = RESULTS / tag
    output.mkdir(parents=True, exist_ok=True)
    archives = archive_runs(tag)
    core.atomic_json(output / "archive_references.json", {arm: {"receipt": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for arm, (p, _) in archives.items()})
    stream = load_stream(tag)
    bounds = archived_boundaries(stream)
    n = bounds[-1]
    signature = {"stream": tag, "seed": SEED, "stream_sha256": hashlib.sha256(json.dumps(stream, sort_keys=True).encode()).hexdigest(),
                 "dino_checkpoint_sha256": checkpoint_sha}
    aug_seed = 500_000 if tag == "p121" else 1_500_000
    buffer_seed = 202604 if tag == "p121" else 202604 + SEED*100
    print(f"{torch.cuda.get_device_name()} | {label} seed {SEED} | {n:,} arrivals | 22 new arms maximum", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        loader = core.ImageLoader(pool, stream["image_names"], cache_limit=4096)
        images = torch.empty((n, 3, 224, 224), dtype=torch.uint8)
        for k, block in enumerate(stream["blocks"]):
            if tag == "s16":
                imgs = s16.decode_s16_block(loader, block, SEED)
            else:
                ids = [frame for batch in block["batches"] for frame in batch]
                imgs = loader.decode_uint8(ids, jitter=False, seed=0)
            images[bounds[k]:bounds[k+1]].copy_(imgs)
        del imgs, loader
        evaluator = core.FMPC1Evaluator(pool, stream)
        model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
        plant = core.pack_plant(model, opt, scaler)
        health = evaluator.measure_health(model)
        probes = evaluator.measure_probes(model)
        ft = endpoint.measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000+100*SEED)
        model.eval()
        z = cache_embeddings(model, images, signature, output)
        sizes = sorted(set(SUBSAMPLES) | {k//8 for k in SIZES})
        profiles = {str(m): median(timed_embedding(model, images[:m])[1] for _ in range(3)) for m in sizes}
        probe_profiles = {}
        for fraction in (1.0, 0.5, 0.25):
            probe = HealthProbe(evaluator, fraction, health["centered_rank"])
            probe.measure(model)
            values = []
            for _ in range(3):
                t = perf_counter()
                probe.measure(model)
                torch.cuda.synchronize()
                values.append(perf_counter()-t)
            probe_profiles[str(fraction)] = {"audit_images": len(probe.evaluator.audit_imgs), "seconds": values, "median_seconds": median(values)}
        core.atomic_json(output / "probe_profiles.json", {"device": torch.cuda.get_device_name(), "step": 0, "profiles": probe_profiles})
        del model, opt, scaler
        torch.cuda.empty_cache()
        telemetry_audit(z, stream, profiles, archives["R4"][1], output, buffer_seed)
        configs = {(k, k//8) for k in SIZES} | {(K_REF, m) for m in SUBSAMPLES}
        layouts = {k: make_layout(stream, k) for k in SIZES}
        features = {(k, m): feature_blocks(z, k, m, layouts[k]) for k, m in sorted(configs)}
        stride = STREAMS[tag][2]
        checkpoints = {*bounds[stride::stride], n}
        context = dict(images=images, evaluator=evaluator, plant=plant, initial=(health, probes, ft),
                       features=features, signature=signature, layouts=layouts, output=output,
                       checkpoints=checkpoints, aug_seed=aug_seed, buffer_seed=buffer_seed)
        new = []
        for k in SIZES:
            if k != K_REF:
                for arm in ("R4", "R5"):
                    new.append(run_arm(f"block_{k}_{arm}", arm, k, k//8, 1.0, 1, context))
                    summarize(new, archives, output, label)
        for m in SUBSAMPLES:
            if m != M_REF:
                for arm in ("R4", "R5"):
                    new.append(run_arm(f"reference_{m}_{arm}", arm, K_REF, m, 1.0, 1, context))
                    summarize(new, archives, output, label)
        for tag, (fraction, period) in HEALTH.items():
            if tag != "A":
                new.append(run_arm(f"health_{tag}", "R5", K_REF, M_REF, fraction, period, context))
                summarize(new, archives, output, label)
    print(f"Completed {label}: {len(new)} arms plus {len(archives)} reused archives", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify both streams, reference receipts and layout without using CUDA.")
    parser.add_argument("--stream", choices=STREAMS, help="Run only the selected stream. Default runs s16 then P1.2.1.")
    args = parser.parse_args()
    if args.check:
        preflight()
        return
    core.set_determinism()
    torch.set_num_threads(1)
    if not torch.cuda.is_available() or len(list(final.CAL_DIR.glob("cal_*.json"))) != 24:
        raise RuntimeError("The edge CUDA environment and 24 Ridge calibration branches are required")
    with core.e202a.BACKBONE.open("rb") as file:
        checkpoint_sha = hashlib.file_digest(file, "sha256").hexdigest()
    for selected in ([args.stream] if args.stream else STREAMS):
        run_stream(selected, checkpoint_sha)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
