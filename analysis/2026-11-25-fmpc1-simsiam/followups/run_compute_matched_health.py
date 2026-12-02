"""Match no-health compute to each health-guided stream/seed, then compare endpoints."""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parent
WORK = Path(os.environ.get("CAFL_E_RESULTS_DIR", ROOT / "results"))
OUTPUT = WORK / "compute_matched_health"
ARCHIVES = (
    ROOT / "results/t4_final_5seed/ablations_abc",
    ROOT / "results/edgelab_constant_cost_sweep",
    ROOT / "results/edgelab_constant_cost_sweep/reference",
)
STREAMS = {"s16": ("s16", 16, 2, 6.1), "p121": ("P121", 55, 5, 21.6)}
SEEDS = (1, 2, 3, 4, 5)
HEALTH_COSTS = (0.75, 1.00)
SECONDS_PER_UPDATE = 0.715
SECONDS_PER_MONITOR = 3.35 / 9.0


def read_runs(directory, stream, seed):
    """Find completed arms with this study's constant-cost and M=128 settings."""
    tag, blocks, _, _ = STREAMS[stream]
    for folder in (directory, *ARCHIVES):
        for path in sorted((folder / f"{stream}_s{seed}").glob("r[45]_*.json")):
            run = json.loads(path.read_text(encoding="utf-8"))
            if (
                run.get("stream") == tag
                and run.get("seed") == seed
                and run.get("subsample_m") == 128
                and run.get("use_sat_scale") is False
                and run.get("cold_start") is False
                and len(run["rows"]) == blocks + 1
                and run["rows"][-1]["block"] == blocks
            ):
                yield path, run


def actions(run):
    return tuple(row["updates"] for row in run["rows"][1:])


def compute_seconds(run, stream):
    schedule = actions(run)
    mon = sum(update > 0 for update in schedule) * SECONDS_PER_MONITOR if run["use_health"] else 0.0
    return sum(schedule) * SECONDS_PER_UPDATE + STREAMS[stream][3] + mon


def select_cost(target_updates, archived, rollout, health_cost, tolerance):
    """Search with update counts alone. Preserve completed training whenever the match is as close."""
    best_saved = min(archived, key=lambda pair: abs(sum(actions(pair[1])) - target_updates))
    saved_updates = sum(actions(best_saved[1]))
    if abs(saved_updates - target_updates) <= tolerance:
        return best_saved[1]["compute_cost"], actions(best_saved[1]), best_saved

    candidates = {}

    def evaluate(cost):
        cost = round(cost, 5)
        if cost not in candidates:
            candidates[cost] = rollout(cost)
        return sum(candidates[cost])

    # A shared replay/admission RNG can make local cost-to-update changes nonmonotone.
    # Retain all evaluated candidates and sample around the best bracket.
    below, above = 0.25, 2.0
    saved = sorted((run["compute_cost"], sum(actions(run))) for _, run in archived)
    for cost, updates in saved:
        if updates >= target_updates and cost < above:
            below = max(below, cost)
        elif updates < target_updates and cost > below:
            above = min(above, cost)
    for _ in range(9):
        mid = round((below + above) / 2, 5)
        updates = evaluate(mid)
        if abs(updates - target_updates) <= tolerance:
            break
        if updates > target_updates:
            below = mid
        else:
            above = mid

    def ranking(cost):
        return (abs(sum(candidates[cost]) - target_updates), abs(cost - health_cost), cost)

    best = min(candidates, key=ranking)
    if abs(sum(candidates[best]) - target_updates) > tolerance:
        for offset in (-0.012, -0.006, -0.003, -0.001, 0.001, 0.003, 0.006, 0.012):
            evaluate(best + offset)
        best = min(candidates, key=ranking)

    replayed = candidates[best]
    if abs(saved_updates - target_updates) <= abs(sum(replayed) - target_updates):
        return best_saved[1]["compute_cost"], actions(best_saved[1]), best_saved
    # Equivalent actions preserve the training path, including replay/admission RNG.
    for pair in archived:
        if actions(pair[1]) == replayed:
            return pair[1]["compute_cost"], replayed, pair
    return best, replayed, None


def run_pairs(pairs, output):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    import torch

    import fmpc1_core as core
    import run_fmpc2 as buffers
    import run_fmpc3_p121_5seed as scoring
    import run_t4_final_consolidation_5seed as final
    import run_t4_overnight_ablations_abc as ablations

    core.set_determinism()
    torch.set_num_threads(1)
    gpu = torch.cuda.get_device_name()
    print(f"Compute-matched ablation on {gpu}: {pairs}", flush=True)
    for stream, seed in pairs:
        tag, _, probe_every, shared_scoring = STREAMS[stream]
        folder = output / f"{stream}_s{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        receipt = folder / "comparisons.json"
        if receipt.is_file():
            print(f"Reusing completed comparisons for {tag} seed {seed}", flush=True)
            continue
        existing = list(read_runs(output, stream, seed))
        saved_no_health = [pair for pair in existing if pair[1]["use_health"] is False]
        saved_health = {run["compute_cost"]: (path, run) for path, run in reversed(existing) if run["use_health"]}
        if not saved_no_health or 0.75 not in saved_health:
            raise RuntimeError(f"Reference archives are missing for {tag} seed {seed}")

        print(f"Loading {tag} seed {seed}", flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            bundle = final.load_subsampled_seed_bundle(pool, tag, seed)
            stream_data, indices, features, encode_s, loader, evaluator, plant, init_h, init_p, init_ft, tau = bundle
            training = dict(
                stream_tag=tag, seed=seed, stream=stream_data, sub_idx_by_blk=indices,
                z_sub_by_blk=features, t_zref_gpu=encode_s, loader=loader, evaluator=evaluator,
                initial_plant=plant, init_h=init_h, init_p=init_p, init_ft=init_ft, tau_dedup=tau,
                probe_every=probe_every, cold_start=False, use_sat_scale=False,
            )

            def rollout(cost):
                buffer_seed = 202604 if tag == "P121" and seed == 1 else 202604 + 100 * seed
                buffer = buffers.DedupReservoirBuffer(capacity=core.BUFFER_CAPACITY, dedup_threshold=tau, seed=buffer_seed)
                policy = ablations.AblationConsolidatedMPC(
                    init_h, final.CAL_DIR, use_health=False, cold_start=False, use_sat_scale=False,
                    compute_cost=cost, action_updates=final.WIDE_ACTIONS,
                )
                result = []
                for block, z_ref in zip(stream_data["blocks"], features, strict=True):
                    _, telemetry, _ = scoring.score_from_cached_zref(z_ref, buffer)
                    action, _ = policy.plan(block["block"], init_h, telemetry, buf_size=len(buffer.images))
                    updates = min(action["updates"], len(block["batches"]))
                    size = len(buffer.images)
                    # Replay and ingestion share this RNG. Consume the exact replay draws without images or training.
                    if action["replay"] and size >= 8:
                        replay_count = int(round(core.BATCH_SIZE * action["replay"]))
                        for _ in range(updates):
                            buffer.rng.choice(size, size=replay_count, replace=(size < replay_count))
                    buffer.ingest_block(torch.zeros((len(z_ref), 1), dtype=torch.uint8), z_ref, int(block["regime"]))
                    result.append(updates)
                return tuple(result)

            check_run = next(run for _, run in saved_no_health if run["compute_cost"] == 0.75)
            check_schedule = rollout(0.75)
            check_matches = sum(a == b for a, b in zip(check_schedule, actions(check_run), strict=True))
            print(f"{tag} seed {seed} cost replay agrees with archived c=0.75 in {check_matches}/{len(check_schedule)} blocks", flush=True)

            comparisons = []
            for health_cost in HEALTH_COSTS:
                if health_cost not in saved_health:
                    arm = "r5_nosat_c1p00"
                    path = folder / f"{arm}.json"
                    ablations.run_ablation_arm(out_path=path, arm_name=arm, use_health=True, compute_cost=health_cost, **training)
                    saved_health[health_cost] = path, json.loads(path.read_text(encoding="utf-8"))
                health_path, health = saved_health[health_cost]
                target = compute_seconds(health, stream)
                target_updates = (target - shared_scoring) / SECONDS_PER_UPDATE
                tolerance = min(2.0, (target * 0.02) / SECONDS_PER_UPDATE)
                cost, planned, pair = select_cost(target_updates, saved_no_health, rollout, health_cost, tolerance)
                print(f"{tag} seed {seed} health c={health_cost:g}: target {target_updates:.2f} no-health updates; choose c={cost:.5f}, predicted {sum(planned)}", flush=True)
                if pair is None:
                    arm = f"r4_matched_c{cost:.5f}".replace(".", "p")
                    path = folder / f"{arm}.json"
                    ablations.run_ablation_arm(out_path=path, arm_name=arm, use_health=False, compute_cost=cost, **training)
                    pair = path, json.loads(path.read_text(encoding="utf-8"))
                    if actions(pair[1]) != planned:
                        raise RuntimeError(f"Trained no-health actions disagree with the pre-training schedule: {path}")
                    saved_no_health.append(pair)
                no_health_path, no_health = pair
                control_compute = compute_seconds(no_health, stream)
                comparisons.append({
                    "stream": tag, "seed": seed, "health_cost": health_cost, "no_health_cost": cost,
                    "health_file": os.path.relpath(health_path, ROOT).replace(os.sep, "/"),
                    "no_health_file": os.path.relpath(no_health_path, ROOT).replace(os.sep, "/"),
                    "health_updates": sum(actions(health)), "no_health_updates": sum(actions(no_health)),
                    "health_compute_s": target, "no_health_compute_s": control_compute,
                    "compute_gap_pct": 100 * (control_compute - target) / target,
                    "delta_ft20_pp": 100 * (health["summary"]["mean_finetune20"] - no_health["summary"]["mean_finetune20"]),
                    "delta_linear_pp": 100 * (health["rows"][-1]["probes"]["mean_linear"] - no_health["rows"][-1]["probes"]["mean_linear"]),
                    "delta_knn_pp": 100 * (health["rows"][-1]["probes"]["mean_knn"] - no_health["rows"][-1]["probes"]["mean_knn"]),
                    "archive_schedule_matches": check_matches, "archive_schedule_blocks": len(check_schedule),
                })
                core.atomic_json(folder / f"comparison_c{health_cost:.2f}.json", comparisons[-1])
            core.atomic_json(receipt, comparisons)
            del bundle, training, stream_data, indices, features, loader, evaluator, plant
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Completed matched comparisons for {tag} seed {seed}", flush=True)


def summarize(output, seed_count=3):
    seeds = SEEDS[:seed_count]
    stem = "matched_comparisons" if seed_count == 3 else "matched_comparisons_5seed"
    title = "Three-seed" if seed_count == 3 else "Five-seed"
    combined = []
    table = [
        f"# {title} compute-matched health ablation",
        "",
        "Compute uses the report's RTX 2080 estimate. Each no-health cost was chosen using the action schedule and compute for its stream and seed. Endpoint scores were held out of cost selection.",
        "",
        f"| Stream | Health cost | No-health costs (seeds 1–{seed_count}) | Worst absolute compute gap | Δ FT20, mean ± SD | Δ linear, mean ± SD | Δ kNN, mean ± SD |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for stream, (tag, *_rest) in STREAMS.items():
        rows = [json.loads((output / f"{stream}_s{seed}" / "comparisons.json").read_text(encoding="utf-8")) for seed in seeds]
        for cost in HEALTH_COSTS:
            cases = [next(row for row in seed_rows if row["health_cost"] == cost) for seed_rows in rows]
            combined.extend(cases)
            selected = ", ".join(f"{row['no_health_cost']:.5f}".rstrip("0") for row in cases)
            max_gap = max(abs(row["compute_gap_pct"]) for row in cases)
            stats = []
            for metric in ("ft20", "linear", "knn"):
                values = [row[f"delta_{metric}_pp"] for row in cases]
                stats.append(f"{mean(values):+.2f} ± {stdev(values):.2f} pp")
            label = "P1.2.1" if tag == "P121" else tag
            table.append(f"| {label} | {cost:g} | {selected} | {max_gap:.2f}% | {' | '.join(stats)} |")

    table.extend(["", f"Deltas are health-guided minus no-health, in percentage points. Per-seed compute, updates, and source files are in `{stem}.json`."])
    for extension, contents in (("json", json.dumps(combined, indent=2)), ("md", "\n".join(table))):
        target = output / f"{stem}.{extension}"
        temp = target.with_suffix(".tmp")
        temp.write_text(contents + "\n", encoding="utf-8")
        temp.replace(target)
    print(f"Wrote {len(combined)} paired comparisons to {output / f'{stem}.md'}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--pair", nargs="+", choices=[f"{stream}:{seed}" for stream in STREAMS for seed in SEEDS])
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--seed-count", type=int, choices=(3, 5), default=3, help="Number of seeds included with --summarize.")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.output_dir.resolve(), args.seed_count)
    else:
        if not args.pair:
            parser.error("Provide --pair or --summarize.")
        pairs = [(stream, int(seed)) for stream, seed in (pair.split(":") for pair in dict.fromkeys(args.pair))]
        run_pairs(pairs, args.output_dir.resolve())


if __name__ == "__main__":
    main()
