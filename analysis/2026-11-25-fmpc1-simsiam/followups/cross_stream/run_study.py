"""Run the cross-stream study with the archived CAFL-E learning and control code."""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(setting, "1")

import numpy as np
import torch

from build_streams import BATCH, OUT, ROOT, read

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fmpc1_core as core
import run_fmpc2 as buffers
import run_fmpc3_p121_5seed as scoring
import run_h1_3metric_5seed as endpoint
import run_t4_final_consolidation_5seed as final
import run_t4_overnight_ablations_abc as ablations


STUDY_RESULTS = ROOT / "results"
LOCK = STUDY_RESULTS / "development_selection.json"
TEST_ARMS = ("frozen", "full_pass", "r3b", "r4a", "r4b", "r5")


def manifest_hash(stream):
    return hashlib.sha256((OUT / f"{stream}.json").read_bytes()).hexdigest()


def choose_audit(evaluator, partition):
    bank = evaluator.audit_bank
    original = read(core.e202a.OUT / "phase-a-validation-split.json")
    index = dict(zip(original["fit"] + original["test"], [*bank.fit, *bank.query], strict=True))
    split = {name: np.array([index[filename] for filename in files]) for name, files in read(OUT / "audit_split.json").items()}
    bank.fit = split["fit"]
    bank.query = split["development_query" if partition == "development" else "test_query"]
    bank.classes = {
        task: [label for label in classes if all((bank.labels[task][indices] == label).sum() >= 5 for indices in split.values())]
        for task, classes in bank.classes.items()
    }
    if len(bank.classes) != 5 or any(len(labels) < 2 for labels in bank.classes.values()):
        raise ValueError(f"Insufficient class support for audit partitions: {bank.classes}")
    return {"counts": {key: len(value) for key, value in split.items()}, "classes": bank.classes,
            "query": "development_query" if partition == "development" else "test_query"}


def decode_block(loader, block, seed):
    if "video" in block:
        video = block["video"]
        strip = np.load(video["file"], mmap_mode="r", allow_pickle=False)
        if strip.dtype != np.uint8 or strip.ndim != 4 or strip.shape[1:] != (224, 224, 3):
            raise ValueError(f"Unexpected frame cache format: {video['file']}")
        return torch.from_numpy(strip[video["first"]:video["stop"]].copy()).permute(0, 3, 1, 2)
    ids = [frame for batch in block["batches"] for frame in batch]
    return loader.decode_uint8(ids, jitter=block["mode"] == "dwell", seed=700_000 + seed * 1000 + block["block"])


def build_bundle(stream, seed, pool):
    loader = core.ImageLoader(pool, stream["image_names"], cache_limit=1024)
    evaluator = core.FMPC1Evaluator(pool, stream)
    audit = choose_audit(evaluator, stream["partition"])
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    plant = core.pack_plant(model, opt, scaler)
    init_health = evaluator.measure_health(model)
    init_probes = evaluator.measure_probes(model)
    init_ft = endpoint.measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000 + 100 * seed)
    sampler = np.random.default_rng(777_000 + final.SUBSAMPLE_M + 17 * seed)
    input_features = []
    model.eval()
    for block in stream["blocks"]:
        imgs = decode_block(loader, block, seed)
        if len(imgs) != block["frames"] or len(imgs) % BATCH:
            raise ValueError(f"Block {block['block']} decoded with unexpected length {len(imgs)}")
        sampled = sampler.choice(len(imgs), size=min(final.SUBSAMPLE_M, len(imgs)), replace=False)
        start = perf_counter()
        z_ref = core.embed_uint8(model, imgs[sampled], batch_size=BATCH)
        torch.cuda.synchronize()
        input_features.append((sampled, z_ref, perf_counter() - start))
    first = input_features[0][1].mean(dim=0)
    inputs = [(indices, core.center_normalize(z_ref, first), seconds) for indices, z_ref, seconds in input_features]
    gram = inputs[0][1] @ inputs[0][1].T
    gram.fill_diagonal_(-1.0)
    tau = (float(np.percentile(gram.amax(dim=1).numpy(), 99)) + 1.0) / 2.0
    del model, opt, scaler
    torch.cuda.empty_cache()
    return loader, evaluator, audit, plant, init_health, init_probes, init_ft, inputs, tau


def run_arm(stream, seed, bundle, arm, cfg, directory, *, probe_every=2):
    loader, evaluator, audit, plant, health, probes, init_ft, inputs, tau = bundle
    path = directory / f"{arm}.json"
    sha = manifest_hash(stream["id"])
    if path.exists():
        saved = read(path)
        if saved["config"] != cfg or saved["manifest_sha256"] != sha or saved["seed"] != seed or len(saved["rows"]) != len(stream["blocks"]) + 1:
            raise ValueError(f"Incompatible prior result at {path}")
        print(f"Reusing {stream['id']} {arm}", flush=True)
        return saved
    directory.mkdir(parents=True, exist_ok=True)
    policy = cfg["policy"]
    monitor = cfg.get("health", False)
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(plant, model, opt, scaler)
    buffer = buffers.DedupReservoirBuffer(dedup_threshold=tau, seed=202604 + 100*seed) if policy in ("fixed", "mpc") else None
    controller = None
    if policy == "mpc":
        controller = ablations.AblationConsolidatedMPC(health, final.CAL_DIR, use_health=monitor, use_sat_scale=False,
                     cold_start=False, compute_cost=cfg["c"], action_updates=final.WIDE_ACTIONS)
    rows = [{"block": 0, "updates": 0, "cum_updates": 0, "health": health, "probes": probes, "probes_fresh": True}]
    started = perf_counter()
    times = dict.fromkeys(("decode_s", "train_s", "reference_s", "score_filter_s", "controller_s", "health_s", "probe_s", "ft20_s"), 0.0)
    total = 0
    print(f"Running {stream['id']} seed {seed} {arm}: {cfg}", flush=True)
    for k, (block, (idx, ref, ref_s)) in enumerate(zip(stream["blocks"], inputs, strict=True)):
        update, replay, info, telemetry = 0, 0.0, None, None
        if policy != "frozen":
            start = perf_counter()
            imgs = decode_block(loader, block, seed)
            times["decode_s"] += perf_counter() - start
            cap = len(imgs) // BATCH
            if policy == "full_pass":
                start = perf_counter()
                for step in range(cap):
                    batch = imgs[step*BATCH:(step+1)*BATCH].to(core.DEVICE).float().div_(255.0)
                    core.e202a.train(model, opt, scaler, batch, 500_000 + seed*1_000_000 + k*1000 + step, native=False)
                torch.cuda.synchronize()
                times["train_s"] += perf_counter() - start
                update = cap
            else:
                times["reference_s"] += ref_s
                scores, telemetry, score_s = scoring.score_from_cached_zref(ref, buffer)
                if controller:
                    action, info = controller.plan(k, health, telemetry, buf_size=len(buffer.images))
                    requested, replay = action["updates"], action["replay"]
                    times["controller_s"] += info["mpc_seconds"]
                else:
                    requested, replay = cfg["updates"], 0.50 if k > 0 else 0.0
                result = final.execute_subsampled_block(model, opt, scaler, buffer, None, cap, imgs, idx, ref,
                         scores, block["regime"], n_steps=requested, replay_ratio=replay,
                         aug_seed_base=500_000 + seed*1_000_000 + k*1000,
                         select_seed=600_000 + seed*1_000_000 + k*1000, use_priority=True)
                update = result["updates"]
                times["train_s"] += result["seconds_train"]
                times["score_filter_s"] += score_s + result["seconds_ingest"]
            del imgs
        total += update
        measure = k + 1 == len(stream["blocks"]) or (probe_every and (k + 1) % probe_every == 0)
        previous_health = health
        if (monitor and update) or (measure and total and total != next(r["cum_updates"] for r in reversed(rows) if r["probes_fresh"])):
            start = perf_counter()
            health = evaluator.measure_health(model)
            times["health_s"] += perf_counter() - start
        forecast = controller.observe_transition(previous_health, telemetry, update, health) if controller else None
        if measure and total != next(r["cum_updates"] for r in reversed(rows) if r["probes_fresh"]):
            start = perf_counter()
            probes = evaluator.measure_probes(model)
            times["probe_s"] += perf_counter() - start
        rows.append({"block": k+1, "phase": block["phase"], "frames": block["frames"], "updates": update,
                     "cum_updates": total, "replay": replay, "health": health, "probes": probes,
                     "probes_fresh": bool(measure), "mpc_info": info, "forecast": forecast, "telemetry": telemetry})
    start = perf_counter()
    ft = endpoint.measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000 + 100*seed) if total else init_ft
    times["ft20_s"] = perf_counter() - start
    result = {"stream": stream["id"], "seed": seed, "arm": arm, "config": cfg, "manifest_sha256": sha, "audit": audit,
              "gpu": torch.cuda.get_device_name(), "step0_ft20": init_ft, "endpoint_finetune20": ft,
              "updates": total, "timing": {**times, "wall_s": perf_counter() - started}, "rows": rows}
    core.atomic_json(path, result)
    print(f"Done {stream['id']} {arm}: {total} updates, FT20 {100*ft['mean_finetune20']:.2f}%, {times['train_s']:.1f}s training", flush=True)
    del model, opt, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return result


def development(seed):
    if LOCK.exists():
        selected = read(LOCK)
        if selected["seed"] != seed:
            raise ValueError(f"The development configuration was already selected with seed {selected['seed']}")
        print(f"Reusing selected R3b={selected['r3b_updates']} and R4-B c={selected['r4b_c']}", flush=True)
        return
    protocol = read(OUT / "controllers.json")
    grids = {"r3b": protocol["R3b"]["grid"], "r4b": protocol["R4-B"]["grid"]}
    scores = {family: {val: [] for val in values} for family, values in grids.items()}
    for tag in protocol["selection"]["streams"]:
        stream = read(OUT / f"{tag}.json")
        assert stream["partition"] == "development"
        with ThreadPoolExecutor(max_workers=2) as pool:
            bundle = build_bundle(stream, seed, pool)
            for family, values in grids.items():
                for val in values:
                    cfg = {"policy": "fixed", "updates": val} if family == "r3b" else {"policy": "mpc", "health": False, "c": val}
                    arm = f"{family}_{val:g}".replace(".", "p")
                    directory = STUDY_RESULTS / "development" / tag / f"seed{seed}"
                    got = run_arm(stream, seed, bundle, arm, cfg, directory, probe_every=0)
                    scores[family][val].append({"stream": tag, "ft20": got["endpoint_finetune20"]["mean_finetune20"], "updates": got["updates"]})
            del bundle
        gc.collect()
    ranked = {}
    for family, candidates in scores.items():
        ranked[family] = sorted(
            [{"candidate": val, "mean_ft20": mean(x["ft20"] for x in observations),
              "mean_updates": mean(x["updates"] for x in observations), "scores": observations} for val, observations in candidates.items()],
            key=lambda row: (-row["mean_ft20"], row["mean_updates"], row["candidate"]),
        )
    selected = {"seed": seed, "r3b_updates": ranked["r3b"][0]["candidate"], "r4b_c": ranked["r4b"][0]["candidate"],
                "rule": protocol["selection"], "ranked_candidates": ranked}
    core.atomic_json(LOCK, selected)
    print(f"Selected R3b={selected['r3b_updates']} and R4-B c={selected['r4b_c']}", flush=True)


def test_stream(tag, seed, arms, *, probe_every=None):
    selected = read(LOCK)
    specs = {"frozen": {"policy": "frozen"}, "full_pass": {"policy": "full_pass", "replay": 0},
             "r3b": {"policy": "fixed", "updates": selected["r3b_updates"]},
             "r4a": {"policy": "mpc", "health": False, "c": 0.75},
             "r4b": {"policy": "mpc", "health": False, "c": selected["r4b_c"]},
             "r5": {"policy": "mpc", "health": True, "c": 0.75}}
    stream = read(OUT / f"{tag}.json")
    assert stream["partition"] == "test"
    if probe_every is None:
        probe_every = 4 if len(stream["blocks"]) >= 20 else 2
    directory = STUDY_RESULTS / "test" / tag / f"seed{seed}"
    with ThreadPoolExecutor(max_workers=2) as pool:
        bundle = build_bundle(stream, seed, pool)
        for arm in dict.fromkeys(arms):
            if arm == "r4b" and specs["r4b"] == specs["r4a"]:
                run_arm(stream, seed, bundle, "r4a", specs["r4a"], directory, probe_every=probe_every)
                core.atomic_json(directory / "r4b_alias.json", {"same_as": "r4a.json", "config": specs["r4b"]})
            else:
                run_arm(stream, seed, bundle, arm, specs[arm], directory, probe_every=probe_every)


def check_inputs():
    if not torch.cuda.is_available() or len(list(final.CAL_DIR.glob("cal_*.json"))) != 24:
        raise RuntimeError("The edge CUDA environment and 24 Ridge calibration branches are required")
    print(f"GPU: {torch.cuda.get_device_name()}", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tags = ("S1", "S8") if (OUT / "S8.json").is_file() else ("S1",)
        for tag in tags:
            stream = read(OUT / f"{tag}.json")
            loader = core.ImageLoader(pool, stream["image_names"])
            for block in stream["blocks"]:
                decoded = decode_block(loader, block, 1)
                if tuple(decoded.shape) != (block["frames"], 3, 224, 224):
                    raise ValueError(f"Bad decoded block: {tag} {block['block']}")
            print(f"Verified decoding for all {len(stream['blocks'])} blocks of {tag}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--develop", action="store_true")
    modes.add_argument("--stream", choices=tuple(f"S{i}" for i in range(1, 12)))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--arms", nargs="+", default=TEST_ARMS, choices=TEST_ARMS)
    parser.add_argument("--probe-every", type=int, default=None)
    args = parser.parse_args()
    core.set_determinism()
    torch.set_num_threads(1)
    if args.check:
        check_inputs()
    elif args.develop:
        development(args.seed)
    else:
        test_stream(args.stream, args.seed, args.arms, probe_every=args.probe_every)


if __name__ == "__main__":
    main()
