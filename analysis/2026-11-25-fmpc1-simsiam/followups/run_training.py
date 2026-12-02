"""Prepare the published CUDA inputs and run a follow-up experiment."""

from argparse import ArgumentParser, REMAINDER
from os import environ
from pathlib import Path
from runpy import run_path
from shutil import copyfile
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from run_five_seed_training import prepare


EXPERIMENTS = {
    "cost": "run_constant_cost_sweep.py",
    "matched": "run_compute_matched_health.py",
    "scoring": "run_adaptive_scoring_pilot.py",
    "sensitivity": "run_sweeps.py",
    "cross-stream": "cross_stream/run_study.py",
    "build-streams": "cross_stream/build_streams.py",
    "build-long-streams": "cross_stream/build_long_streams.py",
}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bdd100k", required=True, type=Path)
    parser.add_argument("--dino", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--work-dir", type=Path, default=ROOT.parents[2] / "outputs/followup-training")
    parser.add_argument("--clip-cache", type=Path, help="Cache containing the native-order S8 frames and data manifest.")
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("experiment_args", nargs=REMAINDER)
    args = parser.parse_args()
    results = prepare(args)
    options = args.experiment_args
    cross = args.work_dir.resolve() / "cross_stream"
    environ["CAFL_E_CROSS_STREAM_DIR"] = str(cross)
    if args.clip_cache is not None:
        environ["CAFL_E_CLIP_CACHE_DIR"] = str(args.clip_cache.resolve())
    if args.experiment == "cross-stream":
        manifests = cross / "manifests"
        manifests.mkdir(parents=True, exist_ok=True)
        for source in (ROOT / "cross_stream/manifests").glob("*.json"):
            target = manifests / source.name
            if not target.exists():
                copyfile(source, target)
        if "--develop" not in options:
            selection = cross / "results/development_selection.json"
            selection.parent.mkdir(parents=True, exist_ok=True)
            if not selection.exists():
                copyfile(ROOT / "results/cross_stream_robustness/results/development_selection.json", selection)
    if args.experiment == "cost":
        if "--output-dir" not in options:
            options += ["--output-dir", str(results / "edgelab_constant_cost_sweep")]
        if "--figure-dir" not in options:
            options += ["--figure-dir", str(args.work_dir.resolve() / "figures")]
    script = ROOT / EXPERIMENTS[args.experiment]
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), *options]
    run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
