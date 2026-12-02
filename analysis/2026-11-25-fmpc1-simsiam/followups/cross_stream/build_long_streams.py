"""Build and audit the long-horizon streams S9–S11 without altering S1–S8 or D1–D2."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import build_streams as bs


LONG_PLANS = {
    "S9": (
        "Long, heterogeneous (48 blk)",
        20261209,
        (
            "Day", "Day", "Other", "Other", "Dusk", "Night", "Night", "Night", "Night", "Night", "Dwell", "Other",
            "Day", "Day", "Day", "Other", "Other", "Dwell", "Night", "Night", "Night", "Night", "Night", "Day",
            "Day", "Other", "Other", "Other", "Dusk", "Night", "Night", "Night", "Night", "Night", "Dwell", "Day",
            "Day", "Day", "Other", "Other", "Dwell", "Night", "Night", "Night", "Night", "Night", "Dwell", "Day",
        ),
    ),
    "S10": (
        "Recurring regimes (40 blk)",
        20261210,
        (("Day",) * 4 + ("Night",) * 4) * 5,
    ),
    "S11": (
        "Abrupt late shift (32 blk)",
        20261211,
        ("Day",) * 23 + ("Night",) * 9,
    ),
}


def make_long_manifest(key: str, label: str, pattern: tuple[str, ...], bank_files: dict, rng: random.Random, pool: dict[str, int]) -> dict:
    """Build a single long stream with 100% unique fresh clips and zero era starvation."""
    available = dict(pool)
    # Pre-reserve clips for Other (eras 2..5) so earlier Day (eras 0..5) blocks cannot starve later Other blocks.
    n_other_blocks = sum(1 for p in pattern if p == "Other")
    other_candidates = sorted(name for name, era in available.items() if 2 <= era < 6)
    if len(other_candidates) < n_other_blocks * bs.K:
        raise ValueError(f"{key} needs {n_other_blocks * bs.K} Other clips, only {len(other_candidates)} available")
    reserved_other = {name: available.pop(name) for name in rng.sample(other_candidates, n_other_blocks * bs.K)}

    images: list[str] = []
    index: dict[str, int] = {}

    def id_for(name: str) -> int:
        if name not in index:
            index[name] = len(images)
            images.append(name)
        return index[name]

    def choose(src: dict[str, int], n: int, lower: int, upper: int) -> list[tuple[str, int]]:
        cands = sorted(name for name, era in src.items() if lower <= era < upper)
        if len(cands) < n:
            raise ValueError(f"{key} needs {n} clips with eras {lower}–{upper - 1}, only {len(cands)} available")
        return [(name, src.pop(name)) for name in rng.sample(cands, n)]

    blocks, clips = [], set()
    for k, phase in enumerate(pattern):
        block = {"block": k, "regime": bs.NAMES.index(phase), "mode": "dwell" if phase == "Dwell" else "fresh", "phase": phase}
        if phase == "Other":
            chosen = choose(reserved_other, bs.K, 2, 6)
        else:
            lo, hi = {"Day": (0, 6), "Dusk": (6, 12), "Night": (12, 18), "Dwell": (0, 6)}[phase]
            chosen = choose(available, 64 if phase == "Dwell" else bs.K, lo, hi)
        clips.update(bs.clip_ids(name for name, _ in chosen))
        slots = [(rng.sample(chosen, bs.BATCH) if phase == "Dwell" else chosen[i:i + bs.BATCH]) for i in range(0, bs.K, bs.BATCH)]
        block.update(
            batches=[[id_for(name) for name, _ in batch] for batch in slots],
            frames=bs.K,
            unique_frames=len(chosen),
            era_counts=dict(sorted(Counter(era for batch in slots for _, era in batch).items())),
        )
        blocks.append(block)

    # Verify zero clip reuse across blocks within the stream (each fresh block uses K unique clips, each dwell 64 unique)
    expected_clips = sum(b["unique_frames"] for b in blocks)
    if len(clips) != expected_clips:
        raise ValueError(f"{key} expected {expected_clips} unique clips within stream, got {len(clips)}")
    banks = {g: [id_for(name) for name in names] for g, names in bank_files.items()}
    assert not (clips & bs.clip_ids(name for names in bank_files.values() for name in names))
    return {
        "id": key,
        "name": label,
        "partition": "test",
        "blocks": blocks,
        "image_names": dict(enumerate(images)),
        "regime_banks": banks,
        "clip_ids": sorted(clips),
    }


def draw_combined_timeline(all_tests: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    colors = dict(zip(bs.NAMES, ("#F6CB6D", "#DE936B", "#7797BD", "#83AA93", "#8E839C", "#BAC6B4", "#0F7372"), strict=True))
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13.0, 7.6), gridspec_kw={"height_ratios": [8, 3.6]}, layout="constrained"
    )

    for ax, group, xmax, title in [
        (ax1, [m for m in all_tests if m["id"] in {f"S{i}" for i in range(1, 9)}], 11.4, "Short & Medium Streams (S1–S8, 2–10 blocks)"),
        (ax2, [m for m in all_tests if m["id"] in {"S9", "S10", "S11"}], 52.5, "Long-Horizon Streams (S9–S11, 32–48 blocks)"),
    ]:
        for y, m in enumerate(group):
            t = 0.0
            gap = 0.04 if xmax < 20 else 0.09
            for b in m["blocks"]:
                width = b["frames"] / bs.K
                tags = ("Day", "Other", "Night", "Night") if b["phase"] == "Mixed" else (b["phase"],)
                for ix, tag in enumerate(tags):
                    cnt = len(tags)
                    ax.add_patch(
                        Rectangle((t + gap / 2, y - 0.32 + ix * 0.64 / cnt), max(width - gap, 0.05), 0.64 / cnt,
                                  facecolor=colors[tag], linewidth=0)
                    )
                t += width
            ax.text(t + (0.2 if xmax < 20 else 0.55), y, f"{len(m['blocks'])} blocks", va="center", fontsize=8.8, color="#334155", fontweight="bold")
        ax.set_yticks(range(len(group)), [f"{m['id']}  {m['name']}" for m in group], fontsize=9.0)
        ax.set_ylim(len(group) - 0.45, -0.55)
        ax.set_xlim(0, xmax)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10.5)
        ax.grid(axis="x", color="#DCE5E5", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)

    ax2.set_xlabel("Cumulative arrivals (1 unit = 1,024 frames)")
    ax2.legend(
        handles=[Patch(facecolor=colors[name], label=name) for name in ("Dwell", "Day", "Dusk", "Night", "Other", "Natural")],
        loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False, ncol=6, fontsize=9.2,
    )
    fig.suptitle("Cross-Stream Robustness Benchmark Suite (S1–S11)", fontsize=14.5, weight="bold")
    fig.savefig(bs.ROOT / "stream_timeline_s1_s11.png", dpi=200, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-only", action="store_true", help="Build S9–S11 without the natural-stream cache.")
    args = parser.parse_args()
    bs.OUT.mkdir(parents=True, exist_ok=True)
    eligible, banks, archive, banned = bs.manifest_sources()
    windows = [] if args.synthetic_only else bs.natural_windows(archive, banned)
    reserved_s8 = {w["clip_id"] for w in windows}
    dev_clips = set()
    for d in ("D1", "D2"):
        dev_clips |= set(bs.read(bs.OUT / f"{d}.json")["clip_ids"])

    # Exclude calibration, audit, regime banks, S8 natural clips, and D1/D2 development clips.
    pool = {name: era for name, era in eligible.items() if Path(name).stem not in (reserved_s8 | dev_clips)}
    print(f"Eligible pool for S9–S11 (disjoint from cal/audit/banks/S8/D1/D2): {len(pool)} clips", flush=True)

    long_manifests = []
    summary = []
    for key, (label, seed, pattern) in LONG_PLANS.items():
        rng = random.Random(seed)
        m = make_long_manifest(key, label, pattern, banks, rng, pool)
        assert not (set(m["clip_ids"]) & banned), f"Banned clip leakage in {key}"
        assert not (set(m["clip_ids"]) & dev_clips), f"Dev clip leakage in {key}"
        assert not (set(m["clip_ids"]) & reserved_s8), f"S8 clip leakage in {key}"
        bs.save(bs.OUT / f"{key}.json", m)
        sha = hashlib.sha256((bs.OUT / f"{key}.json").read_bytes()).hexdigest()
        long_manifests.append(m)
        summary.append({
            "id": key,
            "name": label,
            "partition": "test",
            "construction_seed": seed,
            "blocks": len(m["blocks"]),
            "arrivals": sum(b["frames"] for b in m["blocks"]),
            "source_clips": len(m["clip_ids"]),
            "unique_frames": sum(b["unique_frames"] for b in m["blocks"]),
            "dev_or_cal_or_audit_or_s8_overlap": 0,
            "phase_counts": dict(Counter(pattern)),
            "sha256": sha,
        })
        print(f"{key}: {len(m['blocks'])} blocks, {sum(b['frames'] for b in m['blocks'])} arrivals, {len(m['clip_ids'])} unique clips | {dict(Counter(pattern))}", flush=True)

    bs.save(bs.OUT / "long_suite.json", {
        "batch_size": bs.BATCH,
        "max_block_frames": bs.K,
        "pool_size_excluding_dev_cal_audit_s8": len(pool),
        "within_stream_fresh_clip_overlap": 0,
        "dev_cal_audit_s8_overlap": 0,
        "note": "Each long stream S9–S11 samples independently without replacement from the 48,946-clip eligible pool (0 overlap with calibration, validation audit, regime banks, D1/D2, or S8).",
        "streams": summary,
    })

    short_ids = range(1, 8 if args.synthetic_only else 9)
    all_tests = [bs.read(bs.OUT / f"S{i}.json") for i in short_ids] + long_manifests
    draw_combined_timeline(all_tests)
    print(f"Saved S9–S11 manifests, long_suite.json, and stream_timeline_s1_s11.png at {bs.ROOT}", flush=True)


if __name__ == "__main__":
    main()
