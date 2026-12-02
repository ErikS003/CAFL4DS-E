"""Summarize long-horizon streams S9–S11 (Seed 1) alongside S1–S8."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "results/cross_stream_robustness"
RESULTS = ROOT / "results"
ARMS = {"frozen": "Frozen", "full_pass": "Full pass", "r3b": "R3b", "r4a": "R4-A", "r5": "R5"}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    selected = read(RESULTS / "development_selection.json")
    long_suite = read(ROOT / "long_suite.json")
    tests = long_suite["streams"]
    arms = ARMS if selected["r4b_c"] == 0.75 else {**ARMS, "r4b": "R4-B"}
    lines = [
        "# Long-horizon cross-stream benchmark (S9–S11), seed 1",
        "",
        f"Development selected R3b = {selected['r3b_updates']} updates per block and R4-B c = {selected['r4b_c']:.2f}.",
    ]
    if "r4b" not in arms:
        lines.append("R4-B is the same configuration as R4-A, so they share a result.")
    lines += [
        "",
        "| Stream | Blocks | Arm | Updates | FT20 | Linear | kNN | CKA drift | cRank | Seconds |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    finished = 0
    for stream in tests:
        directory = RESULTS / "test" / stream["id"] / "seed1"
        for key, name in arms.items():
            path = directory / f"{key}.json"
            if not path.is_file():
                continue
            data = read(path)
            if data["stream"] != stream["id"] or data["seed"] != 1 or data["manifest_sha256"] != stream["sha256"]:
                raise ValueError(f"Result does not match registered stream: {path}")
            last = data["rows"][-1]
            probes, h = last["probes"], last["health"]
            ft = data["endpoint_finetune20"]["mean_finetune20"]
            lines.append(
                f"| {stream['id']} | {stream['blocks']} | {name} | {data['updates']} | "
                f"{100*ft:.2f}% | {100*probes['mean_linear']:.2f}% | {100*probes['mean_knn']:.2f}% | "
                f"{h['cka_drift']:.4f} | {h['centered_rank']:.1f} | {data['timing']['wall_s']:.1f} |"
            )
            finished += 1
    lines += ["", f"{finished} of {len(tests) * len(arms)} distinct long-stream/arm results are saved."]
    stage = RESULTS / "long_benchmark_summary.tmp"
    stage.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    stage.replace(RESULTS / "long_benchmark_summary.md")
    print(lines[-1], flush=True)


if __name__ == "__main__":
    main()
