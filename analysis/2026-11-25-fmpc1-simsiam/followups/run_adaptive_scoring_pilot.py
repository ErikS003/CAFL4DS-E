"""Compare fixed versus action-sized scoring pools on a logged stream schedule."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import gc
from hashlib import sha256
from pathlib import Path
import os
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

import fmpc1_core as core
import run_fmpc2 as f2
import run_fmpc3_p121_5seed as p121
import run_fmpc3_s16_5seed as s16
import run_h1_3metric_5seed as h1
import run_t4_final_consolidation_5seed as fin


class TrackedReservoir(f2.DedupReservoirBuffer):
    """Track the sampled replay pixels to verify the two arms see the same data."""

    def start_block(self):
        self.replay_hash = sha256()
        self.replay_frames = 0

    def sample_replay(self, count):
        batch = super().sample_replay(count)
        if batch is not None:
            self.replay_hash.update(memoryview(batch.numpy()).cast("B"))
            self.replay_frames += len(batch)
        return batch


def current_frame_count(action):
    replay_per_batch = int(round(core.BATCH_SIZE * action["replay"]))
    return action["updates"] * (core.BATCH_SIZE - replay_per_batch)


def candidate_count(available, scout_count, current_count):
    if current_count == 0 or current_count == available:
        return scout_count
    # Round N / 0.75 up to a multiple of the 32-frame encoder batch.
    encoder_batches = (4 * current_count + 3 * core.BATCH_SIZE - 1) // (3 * core.BATCH_SIZE)
    return min(available, max(scout_count, core.BATCH_SIZE * encoder_batches))


def decode_block(stream_tag, loader, block, seed):
    if stream_tag == "s16":
        return s16.decode_s16_block(loader, block, seed)
    frame_ids = [frame for batch in block["batches"] for frame in batch]
    return loader.decode_uint8(frame_ids, jitter=False, seed=0)


def encode_topups(stream_tag, seed, stream, loader, scout_indices, scout_embeds, actions, *, fixed_pool=None):
    """Cache only the extra Step-0 embeddings requested by each frozen action."""
    reference, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    del opt, scaler
    reference.eval()
    reference.requires_grad_(False)
    first = decode_block(stream_tag, loader, stream["blocks"][0], seed)
    raw_scout = core.embed_uint8(reference, first[scout_indices[0]])
    ref_mean = raw_scout.mean(dim=0)
    if not torch.equal(core.center_normalize(raw_scout, ref_mean), scout_embeds[0]):
        raise RuntimeError("The reference embeddings differ from the fixed scout.")
    del first, raw_scout

    result = {}
    for k, (block, scout, action) in enumerate(zip(stream["blocks"], scout_indices, actions, strict=True)):
        available = sum(map(len, block["batches"]))
        if fixed_pool is None:
            desired = candidate_count(available, len(scout), current_frame_count(action))
        else:
            desired = min(available, fixed_pool) if action["updates"] else len(scout)
        if desired <= len(scout):
            continue
        others = np.setdiff1d(np.arange(available), scout)
        rng = np.random.default_rng(2_026_200 + seed * 1_009 + k)
        if fixed_pool is None:
            extra = rng.choice(others, size=desired - len(scout), replace=False)
        else:
            # The same prefix makes the 256-frame pool a subset of the 512-frame pool.
            extra = rng.permutation(others)[:desired - len(scout)]
        imgs = decode_block(stream_tag, loader, block, seed)
        torch.cuda.synchronize()
        start = perf_counter()
        extra_embeds = core.center_normalize(core.embed_uint8(reference, imgs[extra]), ref_mean)
        torch.cuda.synchronize()
        encode_s = perf_counter() - start
        result[k] = (
            np.concatenate([scout, extra]),
            torch.cat([scout_embeds[k], extra_embeds]),
            encode_s,
        )
        del imgs
        if len(result) % 10 == 0:
            print(f"  cached extra candidates for {len(result)} blocks (through block {k:02d})", flush=True)

    del reference
    gc.collect()
    torch.cuda.empty_cache()
    return result


def replay_arm(stream_tag, seed, bundle, actions, topups):
    stream, scout_indices, scout_embeds, scout_encode_s, loader, evaluator, plant, _, _, init_ft, tau = bundle
    model, opt, scaler = core.build_simsiam_plant(lr=9e-5)
    core.restore_plant(plant, model, opt, scaler)
    if stream_tag == "P121" and seed == 1:
        buf_seed, seed_mult = 202604, 0
    else:
        buf_seed, seed_mult = 202604 + seed * 100, seed * 1_000_000
    bank = TrackedReservoir(capacity=core.BUFFER_CAPACITY, dedup_threshold=tau, seed=buf_seed)
    rows = []
    for k, (block, action) in enumerate(zip(stream["blocks"], actions, strict=True)):
        imgs = decode_block(stream_tag, loader, block, seed)
        scout = scout_indices[k]
        z_scout = scout_embeds[k]
        scout_scores, _, scout_score_s = p121.score_from_cached_zref(z_scout, bank)
        candidates = None
        extra_encode_s = extra_score_s = 0.0
        current_count = current_frame_count(action)
        extra_selected = max(0, current_count - len(scout))
        n_candidates = len(scout)
        if k in topups:
            indices, embeds, extra_encode_s = topups[k]
            scores, _, extra_score_s = p121.score_from_cached_zref(embeds, bank)
            candidates = (indices, scores)
            n_candidates = len(indices)
            ranked = np.argsort(-scores, kind="stable")[:current_count]
            extra_selected = int(np.count_nonzero(ranked >= len(scout))) + max(0, current_count - len(indices))

        bank.start_block()
        step = fin.execute_subsampled_block(
            model, opt, scaler, bank, None, len(block["batches"]),
            imgs, scout, z_scout, scout_scores, int(block["regime"]),
            n_steps=action["updates"], replay_ratio=action["replay"],
            aug_seed_base=500_000 + seed_mult + k * 1000,
            select_seed=600_000 + seed_mult + k * 1000,
            use_priority=True, priority_candidates=candidates,
        )
        del imgs
        if step["updates"] != action["updates"]:
            raise RuntimeError(f"Block {k} did not execute the logged update count.")
        rows.append({
            "block": k, "mode": block["mode"], "action": action,
            "current_frames": current_count, "scored_candidates": n_candidates,
            "extra_scored_frames": n_candidates - len(scout),
            "selected_outside_scout": extra_selected, "replay_frames": bank.replay_frames,
            "replay_sha256": bank.replay_hash.hexdigest(), "ingest": step["ingest"],
            "mean_loss": step["mean_loss"], "train_s": step["seconds_train"],
            "ingest_s": step["seconds_ingest"], "scout_score_s": scout_score_s,
            "extra_encode_s": extra_encode_s, "extra_score_s": extra_score_s,
        })
        print(f"  block {k:02d}: {action['updates']:2d} updates, {n_candidates:3d} scored candidates", flush=True)

    health = evaluator.measure_health(model)
    probes = evaluator.measure_probes(model)
    del opt, scaler, bank
    gc.collect()
    torch.cuda.empty_cache()
    endpoint_ft = h1.measure_endpoint_finetune(model, evaluator, steps=20, seed=900_000 + seed * 100)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "seed": seed, "stream": stream_tag, "gpu": torch.cuda.get_device_name(0),
        "summary": {
            "updates": sum(a["updates"] for a in actions),
            "topup_blocks": len(topups),
            "scout_encode_s": scout_encode_s,
            **{key: sum(row[key] for row in rows) for key in (
                "scored_candidates", "extra_scored_frames", "replay_frames", "extra_encode_s",
                "extra_score_s", "scout_score_s", "train_s", "ingest_s",
            )},
            "ft20": 100 * endpoint_ft["mean_finetune20"],
            "knn": 100 * probes["mean_knn"], "linear": 100 * probes["mean_linear"],
            "centered_rank": health["centered_rank"], "cka_drift": health["cka_drift"],
        },
        "init_finetune20": init_ft, "endpoint_finetune20": endpoint_ft, "rows": rows,
    }


def verify_match(fixed, other):
    for a, b in zip(fixed["rows"], other["rows"], strict=True):
        for field in ("action", "current_frames", "ingest", "replay_frames", "replay_sha256"):
            if a[field] != b[field]:
                raise RuntimeError(f"Unmatched {field} on block {a['block']}.")


def run_fixed_pools(stream_tag, seed, actions, output, pools):
    """Run only additional pools, using the existing fixed-scout receipt as the control."""
    original = core.read_json(output / "fixed_scout.json")
    if [row["action"] for row in original["rows"]] != actions:
        raise RuntimeError("The saved scout control does not match the requested action schedule.")
    arms = {"fixed_scout": original}
    adaptive_path = output / "adaptive_pool.json"
    if adaptive_path.exists():
        arms["adaptive_pool"] = core.read_json(adaptive_path)
        verify_match(original, arms["adaptive_pool"])

    pending = []
    for size in dict.fromkeys(pools):
        arm = f"fixed_pool_{size}"
        out_path = output / f"{arm}.json"
        if out_path.exists():
            arms[arm] = core.read_json(out_path)
            verify_match(original, arms[arm])
            print(f"[{stream_tag} seed {seed}] Reusing {arm}", flush=True)
        else:
            pending.append((arm, size, out_path))

    if pending:
        with ThreadPoolExecutor(max_workers=4) as pool:
            bundle = fin.load_subsampled_seed_bundle(pool, stream_tag, seed)
            stream, scout, embeds, _, loader, *_ = bundle
            for arm, size, out_path in pending:
                print(f"[{stream_tag} seed {seed}] Preparing {arm}", flush=True)
                cache = encode_topups(stream_tag, seed, stream, loader, scout, embeds, actions, fixed_pool=size)
                print(f"[{stream_tag} seed {seed}] Running {arm}", flush=True)
                arms[arm] = replay_arm(stream_tag, seed, bundle, actions, cache)
                arms[arm]["fixed_pool_size"] = size
                verify_match(original, arms[arm])
                core.atomic_json(out_path, arms[arm])
                print(f"[{stream_tag} seed {seed}] {arm} FT20: {arms[arm]['summary']['ft20']:.3f}%", flush=True)

    comparisons = {
        "seed": seed, "stream": stream_tag, "replay_and_ingest_matched": True,
        "fixed_pool_applies_on": "blocks with an active update",
        "scout_and_admission_frames_per_block": fin.SUBSAMPLE_M,
        "arms": {name: data["summary"] for name, data in arms.items()},
    }
    core.atomic_json(output / "fixed_pool_comparison.json", comparisons)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--stream", choices=("s16", "p121"), default="s16")
    parser.add_argument("--fixed-pool", type=int, nargs="+", choices=(256, 512),
                        help="Run only these fixed candidate pools using the existing scout control.")
    args = parser.parse_args()
    seed = args.seed
    stream_tag = "s16" if args.stream == "s16" else "P121"
    run_key = f"{args.stream}_s{seed}"
    core.set_determinism()
    torch.set_num_threads(1)
    archive = Path(__file__).resolve().parent / "results/t4_final_5seed/ablations_abc"
    reference_path = archive / run_key / "r5_nosat_c0p75.json"
    reference = core.read_json(reference_path)
    actions = [row["action"] for row in reference["rows"][1:]]
    output = core.OUT_ROOT / "adaptive_scoring_pilot" / run_key
    output.mkdir(parents=True, exist_ok=True)

    device = torch.cuda.get_device_name(0)
    print(f"[{stream_tag} seed {seed}] Starting on {device} with {len(actions)} logged blocks and "
          f"{sum(action['updates'] for action in actions)} updates per arm.", flush=True)
    if args.fixed_pool:
        run_fixed_pools(stream_tag, seed, actions, output, args.fixed_pool)
        return

    with ThreadPoolExecutor(max_workers=4) as pool:
        bundle = fin.load_subsampled_seed_bundle(pool, stream_tag, seed)
        stream, scout, scout_embeds, _, loader, *_ = bundle
        if len(stream["blocks"]) != len(actions):
            raise RuntimeError("The stream and logged action schedule have different lengths.")
        print(f"[{stream_tag} seed {seed}] Preparing extra reference scores.", flush=True)
        topups = encode_topups(stream_tag, seed, stream, loader, scout, scout_embeds, actions)
        arms = {}
        for arm, cache in (("fixed_scout", {}), ("adaptive_pool", topups)):
            print(f"[{stream_tag} seed {seed}] Running {arm}", flush=True)
            arms[arm] = replay_arm(stream_tag, seed, bundle, actions, cache)
            core.atomic_json(output / f"{arm}.json", arms[arm])
            print(f"[{stream_tag} seed {seed}] {arm} FT20: {arms[arm]['summary']['ft20']:.3f}%", flush=True)

    fixed, adaptive = arms["fixed_scout"], arms["adaptive_pool"]
    verify_match(fixed, adaptive)
    fixed_ft = fixed["summary"]["ft20"]
    archived_ft = 100 * reference["endpoint_finetune20"]["mean_finetune20"]
    comparison = {
        "reference_schedule": reference_path.relative_to(archive).as_posix(),
        "replay_and_ingest_matched": True,
        "archived_ft20": archived_ft,
        "fixed_scout_minus_archived_ft20_pp": fixed_ft - archived_ft,
        "arms": {name: data["summary"] for name, data in arms.items()},
        "adaptive_minus_fixed": {
            key: adaptive["summary"][key] - fixed["summary"][key]
            for key in ("ft20", "knn", "linear", "centered_rank", "cka_drift")
        },
    }
    core.atomic_json(output / "comparison.json", comparison)
    print(comparison, flush=True)


if __name__ == "__main__":
    main()
