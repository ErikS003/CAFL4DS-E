"""Rerun the ten-arm five-seed comparison with the archived stream definitions."""

from argparse import ArgumentParser
from hashlib import file_digest
import os
from pathlib import Path
from shutil import copyfile


ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "training_inputs"
DEFAULT_WORK_DIR = ROOT.parents[1] / "outputs" / "five-seed-training"
DINO_SHA256 = "bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e"
HEADS_SHA256 = "d28be00e4d849ffc6e3f7c37c67510cde1efc919a27230753af8e9eb43d2161d"
HEADS = INPUTS / "phase-a-settled-heads.pt"


def check_sha256(path: Path, expected: str) -> None:
    with path.open("rb") as file:
        actual = file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}")


def prepare(args) -> Path:
    results = args.work_dir.resolve() / "results"
    e202 = args.work_dir.resolve() / "e202"
    for relative in ("images/100k/train", "images/100k/val", "labels/det_20/det_val.json"):
        path = args.bdd100k / relative
        if not path.exists():
            raise FileNotFoundError(path)
    if not (args.upstream / "cafl4ds" / "__init__.py").is_file():
        raise FileNotFoundError(f"Expected the pinned cafl4ds checkout at {args.upstream}")
    check_sha256(args.dino, DINO_SHA256)
    check_sha256(HEADS, HEADS_SHA256)

    for source in sorted(INPUTS.rglob("*.json")):
        relative = source.relative_to(INPUTS)
        parent = e202 if relative.parts[0] in ("e203", "phase-bc") or relative.name.startswith("phase-a-") else results
        target = parent / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and relative.name != "phase-a-validation-split.json":
            if target.read_bytes() != source.read_bytes():
                raise ValueError(f"Existing input differs from the released manifest: {target}")
        elif not target.exists():
            copyfile(source, target)

    os.environ.update(
        CAFL_E_RESULTS_DIR=str(results),
        CAFL_E_E202_DIR=str(e202),
        CAFL_E_BDD100K=str(args.bdd100k.resolve()),
        CAFL_E_DINO_CHECKPOINT=str(args.dino.resolve()),
        CAFL_E_UPSTREAM=str(args.upstream.resolve()),
        CAFL_E_SETTLED_HEADS=str(HEADS),
    )
    return results


def rerun_full_pass(stream_tag: str, seed: int) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import run_baseline_ft20_replay as ft20
    import run_fmpc1 as phase1
    import run_main_3seed_c0p75_baselines as baselines
    import run_p121_accept_all_5seed as p121
    import run_s16_ablation_ladder as s16

    arm = "accept_all" if stream_tag == "s16" else "accept_all_1747"
    if not ft20.saved_receipt_path(stream_tag, seed, arm).exists():
        if stream_tag == "P121":
            p121.run_accept_all_seed(seed, publish_progress=False)
        elif seed == 1:
            phase1.run_seed1("1", accept_all_only=True)
        else:
            s16.run_seed(seed, arms=(arm,))

    if not ft20.ft20_out_path(stream_tag, seed, arm).exists():
        with ThreadPoolExecutor(max_workers=4) as pool:
            stream, loader, evaluator, plant, _, _, init_ft = baselines.load_light_seed_bundle(pool, stream_tag, seed)
            ft20.replay_one_arm(
                stream_tag=stream_tag,
                seed=seed,
                arm=arm,
                stream=stream,
                zref_by_block=None,
                loader=loader,
                evaluator=evaluator,
                initial_plant=plant,
                init_ft=init_ft,
                tau_dedup=0.0,
            )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bdd100k", type=Path, required=True)
    parser.add_argument("--dino", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--stream", choices=("both", "s16", "p121"), default="both")
    parser.add_argument("--seeds", type=int, nargs="+", choices=range(1, 6), default=list(range(1, 6)))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Validate paths, checkpoint hashes, imports and CUDA.")
    mode.add_argument("--smoke", action="store_true", help="Run the short historical s16 full-pass smoke test.")
    args = parser.parse_args()
    results = prepare(args)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training. Use the CPU analysis command to rebuild the report.")

    import fmpc1_core as core
    import run_fmpc1 as phase1
    from run_t4_extend_to_5seed import extend_seed

    core.set_determinism()
    torch.set_num_threads(1)
    print(f"CUDA device: {torch.cuda.get_device_name(0)}. Output: {results}", flush=True)
    if args.check:
        return
    if args.smoke:
        phase1.run_seed1("1", smoke=True, accept_all_only=True)
        return

    streams = {"both": ("s16", "P121"), "s16": ("s16",), "p121": ("P121",)}
    for stream_tag in streams[args.stream]:
        for seed in dict.fromkeys(args.seeds):
            extend_seed(stream_tag, seed)
            rerun_full_pass(stream_tag, seed)


if __name__ == "__main__":
    main()
