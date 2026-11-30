"""FMPC-1 Core: Dwell-skewed BDD100K stream, macro-steerable filter, and DINO-init SimSiam plant.

Reuses the exact verified P1.2.5 / E202 / E203 DINO-init SimSiam vehicle (ViT-B/16, 224px,
settled heads, lr=9e-5, layer_decay=0.75, AdamW wd=0.05 with no-decay protections) and
disjoint evaluation banks already cached on disk.
"""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from torchvision.transforms import v2

# Import verified E202/E203 harness directly from parent analysis directory.
PARENT_DIR = Path(__file__).resolve().parents[1] / "2026-11-09-one-step-mpc"
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

import run_e202_phase_a as e202a  # noqa: E402
import e202d_metrics as e202m  # noqa: E402

OUT_ROOT = Path(os.environ.get("CAFL_E_RESULTS_DIR", Path(__file__).resolve().parent / "results"))
E203_STREAM_PATH = e202a.OUT / "e203" / "stream.json"
SETTLED_HEADS_PATH = Path(os.environ.get("CAFL_E_SETTLED_HEADS", e202a.OUT / "phase-a-settled-heads.pt"))
HEALTH_PANELS_PATH = e202a.OUT / "phase-bc" / "health-panels.json"

DEVICE = e202a.DEVICE
BATCH_SIZE = 32
BUFFER_CAPACITY = 256
NUM_ANCHORS = 8

# 16 macro-blocks x 32 arriving minibatches = 512 arriving minibatches (16,384 arriving frames).
# Format: (regime_group_id, mode) where mode in {"fresh", "dwell"}.
# Dwell blocks mimic monotonous camera cruising (small 64-scene rolling pool with mild frame jitter).
BLOCK_SPEC: list[tuple[int, str]] = [
    (3, "fresh"),  # 0: initial bright day
    (3, "dwell"),  # 1: monotonous bright dwell
    (3, "dwell"),  # 2: monotonous bright dwell (Phase 2 State A)
    (3, "dwell"),  # 3: monotonous bright dwell
    (0, "fresh"),  # 4: novel shift -> dark night (Phase 2 State B)
    (0, "fresh"),  # 5: continued dark night
    (3, "fresh"),  # 6: return bright day
    (3, "dwell"),  # 7: monotonous bright dwell (Phase 2 State C)
    (3, "dwell"),  # 8: monotonous bright dwell
    (1, "fresh"),  # 9: rare dim urban / dusk burst (Phase 2 State D)
    (3, "dwell"),  # 10: monotonous bright dwell
    (3, "dwell"),  # 11: monotonous bright dwell
    (2, "fresh"),  # 12: overcast / shaded day shift
    (2, "fresh"),  # 13: continued overcast / shaded day
    (0, "fresh"),  # 14: night return
    (0, "fresh"),  # 15: continued night return
]
BATCHES_PER_BLOCK = 32
TOTAL_BLOCKS = len(BLOCK_SPEC)
TOTAL_ARRIVING_BATCHES = TOTAL_BLOCKS * BATCHES_PER_BLOCK  # 512
TOTAL_UPDATE_BUDGET = 192  # 37.5% of arriving minibatches (mean 12/block)
DWELL_POOL_SIZE = 64

# Phase 2 fork checkpoints (taken right BEFORE the indicated block starts on Uniform-Budget run).
# Clean 2x2 factorial of {early, late} x {monotonous dwell, novel regime shift}.
PHASE2_FORK_BLOCKS = {
    "A_dwell_early": 2,   # G3 monotonous dwell (after 24 updates)
    "B_shift_early": 4,   # G3 -> G0 dark night shift (after 48 updates)
    "C_dwell_late": 8,    # G3 monotonous dwell (after 96 updates)
    "D_shift_late": 12,   # G3 -> G2 overcast shift (after 144 updates)
}

# Phase 2 macro-filter action menu (applied over 1 macro-block = 32 arriving minibatches).
# Each action: (updates_in_block, replay_ratio, filter_mode, alpha_coverage)
# filter_mode: "uniform" (uniform reservoir + random batch admit) or
#              "cov_dedup" (dedup+coverage-balanced buffer + steerable alpha novelty/coverage admit)
MACRO_ACTIONS: dict[str, dict[str, Any]] = {
    "hold": {"updates": 0, "replay": 0.0, "filter": "uniform", "alpha": 0.5},
    "low_curr": {"updates": 8, "replay": 0.0, "filter": "uniform", "alpha": 0.5},
    "high_curr": {"updates": 24, "replay": 0.0, "filter": "uniform", "alpha": 0.5},
    "low_rep50": {"updates": 8, "replay": 0.50, "filter": "uniform", "alpha": 0.5},
    "high_rep50": {"updates": 24, "replay": 0.50, "filter": "uniform", "alpha": 0.5},
    "low_cov_rep50": {"updates": 8, "replay": 0.50, "filter": "cov_dedup", "alpha": 0.5},
    "high_cov_rep50": {"updates": 24, "replay": 0.50, "filter": "cov_dedup", "alpha": 0.5},
}


def set_determinism() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=True)


def atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    e202a.atomic(path, data)


def read_json(path: Path) -> Any:
    return e202a.read(path)


def midranks(values: np.ndarray) -> np.ndarray:
    """Exact midrank normalization matching cafl4ds.filters.steerable.midranks."""
    n = len(values)
    if n <= 1:
        return np.full(n, 0.5, dtype=np.float64)
    below = (values[:, None] > values[None, :]).sum(axis=1)
    tied = (values[:, None] == values[None, :]).sum(axis=1)
    return (below + 0.5 * (tied - 1)) / (n - 1)


def build_dwell_stream(seed: int = 1, smoke: bool = False) -> dict[str, Any]:
    """Build deterministic dwell-skewed stream purely from E203 seed-1 verified clip-disjoint pools."""
    e203_stream = read_json(E203_STREAM_PATH)
    pattern = e203_stream["pattern"]
    block_len = e203_stream["block"]
    rng = np.random.default_rng(20261125 + seed * 101)
    if str(seed) in e203_stream["streams"]:
        raw_batches = e203_stream["streams"][str(seed)]
        extra_shuffle = False
    else:
        raw_batches = e203_stream["streams"]["1"]
        extra_shuffle = True

    # Reconstruct per-regime unique image pools from E203 seed stream (already verified disjoint from
    # AuditBank, health-panels, settling well, and E203 4x64 regime banks).
    pools: dict[int, list[int]] = {0: [], 1: [], 2: [], 3: []}
    for b_idx, reg in enumerate(pattern):
        start = b_idx * block_len
        for batch in raw_batches[start : start + block_len]:
            pools[int(reg)].extend(int(i) for i in batch)

    # Verify zero overlap with regime evaluation banks.
    bank_ids = {int(i) for ids in e203_stream["banks"].values() for i in ids}
    for g, imgs in pools.items():
        assert len(imgs) == len(set(imgs)), f"Duplicate images in E203 pool {g}"
        assert not bank_ids.intersection(imgs), f"Leakage with E203 regime bank in group {g}"
        if extra_shuffle:
            perm = rng.permutation(len(imgs))
            pools[g] = [imgs[int(j)] for j in perm]

    cursors = {g: 0 for g in pools}

    spec = BLOCK_SPEC[:4] if smoke else BLOCK_SPEC
    batches_per_blk = 4 if smoke else BATCHES_PER_BLOCK

    blocks: list[dict[str, Any]] = []
    for k, (reg, mode) in enumerate(spec):
        if mode == "fresh":
            need = batches_per_blk * BATCH_SIZE
            chosen = pools[reg][cursors[reg] : cursors[reg] + need]
            if len(chosen) < need:
                raise ValueError(f"Insufficient unique images in group {reg}: need {need}, got {len(chosen)}")
            cursors[reg] += need
            blk_batches = [chosen[i : i + BATCH_SIZE] for i in range(0, need, BATCH_SIZE)]
            is_jittered = [False] * batches_per_blk
            unique_count = len(set(chosen))
        elif mode == "dwell":
            pool_sz = min(DWELL_POOL_SIZE, len(pools[reg]) - cursors[reg])
            if pool_sz < BATCH_SIZE:
                raise ValueError(f"Insufficient images for dwell pool in group {reg}")
            local_pool = np.array(pools[reg][cursors[reg] : cursors[reg] + pool_sz], dtype=np.int64)
            cursors[reg] += pool_sz
            blk_batches = []
            for _ in range(batches_per_blk):
                # Sample 32 distinct frames from the 64-scene local dwell pool (no exact within-batch duplicates).
                pick = rng.choice(local_pool, size=BATCH_SIZE, replace=False).tolist()
                blk_batches.append([int(x) for x in pick])
            is_jittered = [True] * batches_per_blk
            unique_count = int(pool_sz)
        else:
            raise ValueError(f"Unknown block mode: {mode}")

        blocks.append(
            {
                "block": k,
                "regime": int(reg),
                "mode": mode,
                "batches": blk_batches,
                "jittered": is_jittered,
                "unique_images": unique_count,
            }
        )

    return {
        "seed": seed,
        "smoke": smoke,
        "batches_per_block": batches_per_blk,
        "blocks": blocks,
        "regime_banks": {str(k): [int(x) for x in v] for k, v in e203_stream["banks"].items()},
        "image_names": e203_stream["image_names"],
        "pools_consumed": cursors,
    }


class ImageLoader:
    """Thread-pooled 224px uint8 image decoder with lightweight LRU-style tensor caching and dwell jitter."""

    def __init__(self, pool: ThreadPoolExecutor, image_names: dict[str, str], cache_limit: int = 2500):
        self.pool = pool
        self.train_root = e202a.DATA / "images" / "100k" / "train"
        self.image_names = image_names
        self.cache: dict[int, torch.Tensor] = {}
        self.cache_order: list[int] = []
        self.cache_limit = cache_limit
        # Mild realistic frame-to-frame camera jitter for dwell blocks so repeated dwell scenes
        # behave like consecutive video frames rather than byte-identical duplicates.
        self.dwell_jitter = v2.Compose(
            [
                v2.RandomResizedCrop(224, scale=(0.90, 1.0), ratio=(0.95, 1.05), antialias=True),
                v2.ColorJitter(brightness=0.04, contrast=0.04, saturation=0.03),
            ]
        )

    def _load_uint8(self, idx: int) -> torch.Tensor:
        if idx in self.cache:
            return self.cache[idx]
        path = self.train_root / self.image_names[str(idx)]
        tensor = e202a.image_tensor(path)
        self.cache[idx] = tensor
        self.cache_order.append(idx)
        if len(self.cache_order) > self.cache_limit:
            old = self.cache_order.pop(0)
            self.cache.pop(old, None)
        return tensor

    def decode_uint8(self, indices: list[int], *, jitter: bool = False, seed: int = 0) -> torch.Tensor:
        missing = [i for i in dict.fromkeys(indices) if i not in self.cache]
        if missing:
            paths = [self.train_root / self.image_names[str(i)] for i in missing]
            decoded = list(self.pool.map(e202a.image_tensor, paths))
            for i, t in zip(missing, decoded, strict=True):
                self.cache[i] = t
                self.cache_order.append(i)
            while len(self.cache_order) > self.cache_limit:
                old = self.cache_order.pop(0)
                self.cache.pop(old, None)
        batch = torch.stack([self.cache[i] for i in indices])
        if jitter:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                out = []
                for img in batch:
                    fimg = self.dwell_jitter(img.float().div_(255.0))
                    out.append((fimg.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8))
                batch = torch.stack(out)
        return batch


def build_simsiam_plant(lr: float = 9e-5) -> tuple[torch.nn.Module, torch.optim.Optimizer, torch.amp.GradScaler]:
    """Construct the exact P1.2.5 DINO-init SimSiam model + settled heads + protected AdamW."""
    if not SETTLED_HEADS_PATH.exists():
        raise FileNotFoundError(f"Missing settled heads: {SETTLED_HEADS_PATH}")
    model = e202a.learner(native=False)
    head_state = torch.load(SETTLED_HEADS_PATH, map_location="cpu", weights_only=True)
    mismatched = model.load_state_dict(head_state, strict=False)
    if mismatched.unexpected_keys or any(not k.startswith("encoder.") for k in mismatched.missing_keys):
        raise ValueError("Settled SimSiam heads mismatch")
    groups = e202a.optim_groups.param_groups(model, lr, 0.05, layer_decay=0.75, no_decay=True)
    optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=0.05, fused=True)
    scaler = torch.amp.GradScaler(DEVICE, init_scale=128.0)
    return model, optimizer, scaler


def pack_plant(model, optimizer, scaler) -> dict[str, Any]:
    return {
        "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "scaler": copy.deepcopy(scaler.state_dict()),
    }


def restore_plant(state: dict[str, Any], model, optimizer, scaler) -> None:
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    optimizer.zero_grad(set_to_none=True)
    scaler.load_state_dict(state["scaler"])


@torch.no_grad()
def embed_uint8(model: torch.nn.Module, images_u8: torch.Tensor, batch_size: int = 32) -> torch.Tensor:
    """Fast fp16 no-grad normalized backbone embedding on GPU, returned on CPU float32."""
    was_training = model.training
    model.eval()
    parts = []
    try:
        with torch.autocast(DEVICE, dtype=torch.float16):
            for chunk in images_u8.split(batch_size):
                x = chunk.to(DEVICE, non_blocking=True).float().div_(255.0)
                parts.append(model.encoder.embed(x).float().cpu())
    finally:
        model.train(was_training)
    return torch.cat(parts, dim=0)


class StreamingFilterBuffer:
    """Bounded replay buffer (capacity M=256) with either Uniform Reservoir or Coverage-Dedup admission.

    All filtering signals are strictly label-free (encoder embeddings only).
    Regime IDs are stored solely for post-hoc diagnostic entropy reporting — never read by selection.
    """

    def __init__(
        self,
        capacity: int = BUFFER_CAPACITY,
        mode: str = "uniform",
        centroids: torch.Tensor | None = None,
        dedup_threshold: float = 0.92,
        seed: int = 2026,
    ):
        self.capacity = capacity
        self.mode = mode  # "uniform" or "cov_dedup"
        self.centroids = F.normalize(centroids.float().cpu(), dim=1) if centroids is not None else None
        self.dedup_threshold = dedup_threshold
        self.rng = np.random.default_rng(seed)

        self.images: list[torch.Tensor] = []  # each [3, 224, 224] uint8
        self.embeds: list[torch.Tensor] = []  # each [768] L2-normalized float32
        self.clusters: list[int] = []
        self.regimes_diag: list[int] = []  # diagnostic only!
        self.seen: int = 0
        self.admitted_total: int = 0
        self.dedup_rejected_total: int = 0

    def clone(self) -> "StreamingFilterBuffer":
        dup = StreamingFilterBuffer(
            capacity=self.capacity,
            mode=self.mode,
            centroids=self.centroids,
            dedup_threshold=self.dedup_threshold,
            seed=0,
        )
        dup.rng = copy.deepcopy(self.rng)
        dup.images = list(self.images)  # uint8 tensors are never mutated in-place
        dup.embeds = [e.clone() for e in self.embeds]
        dup.clusters = list(self.clusters)
        dup.regimes_diag = list(self.regimes_diag)
        dup.seen = self.seen
        dup.admitted_total = self.admitted_total
        dup.dedup_rejected_total = self.dedup_rejected_total
        return dup

    def set_mode(self, mode: str) -> None:
        self.mode = mode

    def _assign_cluster(self, z_unit: torch.Tensor) -> np.ndarray:
        if self.centroids is None:
            return np.zeros(len(z_unit), dtype=np.int64)
        return (z_unit @ self.centroids.T).argmax(dim=1).numpy()

    def _embed_matrix(self) -> torch.Tensor | None:
        if not self.embeds:
            return None
        return torch.stack(self.embeds, dim=0)

    def score_candidates(
        self, z_unit: torch.Tensor, alpha: float = 0.5
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Score incoming block candidates using label-free novelty + anchor-coverage deficit.

        Also returns pure label-free block telemetry (incoming_novelty, within_block_redundancy).
        """
        n = len(z_unit)
        # 1. Within-block redundancy: mean max cosine similarity to another frame in the same block.
        sim_self = z_unit @ z_unit.T
        sim_self.fill_diagonal_(-1.0)
        within_nn_sim = sim_self.amax(dim=1).numpy()
        within_redundancy = float(within_nn_sim.mean())

        # 2. Novelty relative to current bounded buffer (1 - max cosine sim to buffer).
        buf_mat = self._embed_matrix()
        if buf_mat is None or len(buf_mat) == 0:
            nov_dist = 1.0 - within_nn_sim
            incoming_novelty = float(nov_dist.mean())
            buffer_nn_sim_mean = float(within_nn_sim.mean())
        else:
            sim_buf = z_unit @ buf_mat.T
            max_sim = sim_buf.amax(dim=1).numpy()
            nov_dist = 1.0 - max_sim
            incoming_novelty = float(nov_dist.mean())
            buffer_nn_sim_mean = float(max_sim.mean())

        # 3. Coverage deficit over frozen warm k-means anchors (exact steerable.py logic).
        cand_clusters = self._assign_cluster(z_unit)
        k_c = len(self.centroids) if self.centroids is not None else 1
        if self.clusters:
            counts = np.bincount(self.clusters, minlength=k_c).astype(np.float64)
            occ = counts / counts.sum()
        else:
            occ = np.full(k_c, 1.0 / k_c, dtype=np.float64)
        target = np.full(k_c, 1.0 / k_c, dtype=np.float64)
        deficit = np.maximum(0.0, target - occ)[cand_clusters]

        # Combine via midranks (steerable.py formula).
        score = alpha * midranks(deficit) + (1.0 - alpha) * midranks(nov_dist)

        telemetry = {
            "incoming_novelty": incoming_novelty,
            "buffer_nn_sim": buffer_nn_sim_mean,
            "within_block_redundancy": within_redundancy,
            "frac_above_dedup": float((1.0 - nov_dist > self.dedup_threshold).mean()),
            "coverage_deficit_mean": float(deficit.mean()),
        }
        return score, telemetry

    def ingest_block(self, images_u8: torch.Tensor, z_unit: torch.Tensor, regime_diag: int) -> dict[str, int]:
        """Ingest arriving block images into the bounded M=256 buffer according to self.mode."""
        clusters = self._assign_cluster(z_unit)
        admitted = 0
        dedup_rej = 0

        if self.mode == "uniform":
            # Classic Vitter Algorithm R uniform reservoir over all arriving frames.
            for idx in range(len(images_u8)):
                self.seen += 1
                if len(self.images) < self.capacity:
                    self.images.append(images_u8[idx])
                    self.embeds.append(z_unit[idx])
                    self.clusters.append(int(clusters[idx]))
                    self.regimes_diag.append(int(regime_diag))
                    admitted += 1
                else:
                    slot = int(self.rng.integers(0, self.seen))
                    if slot < self.capacity:
                        self.images[slot] = images_u8[idx]
                        self.embeds[slot] = z_unit[idx]
                        self.clusters[slot] = int(clusters[idx])
                        self.regimes_diag[slot] = int(regime_diag)
                        admitted += 1
        elif self.mode == "cov_dedup":
            # Label-free dedup + coverage-balanced eviction:
            # 1) Reject near-duplicates (max cosine sim to current buffer > dedup_threshold).
            # 2) When full, evict a random member of the MOST OVER-REPRESENTED anchor cluster
            #    (preferring high-density members), keeping all regimes alive inside M=256.
            k_c = len(self.centroids) if self.centroids is not None else 1
            buf_mat = self._embed_matrix()
            # Pre-allocate tensor buffer for fast incremental cosine checks.
            mat = torch.zeros((self.capacity, z_unit.shape[1]), dtype=torch.float32)
            cur_len = len(self.embeds)
            if cur_len > 0 and buf_mat is not None:
                mat[:cur_len] = buf_mat
            counts = np.bincount(self.clusters, minlength=k_c) if self.clusters else np.zeros(k_c, dtype=np.int64)

            for idx in range(len(images_u8)):
                self.seen += 1
                zi = z_unit[idx]
                ci = int(clusters[idx])
                if cur_len > 0:
                    max_sim = float((mat[:cur_len] @ zi).max())
                    if max_sim > self.dedup_threshold:
                        dedup_rej += 1
                        continue
                if cur_len < self.capacity:
                    self.images.append(images_u8[idx])
                    self.embeds.append(zi)
                    self.clusters.append(ci)
                    self.regimes_diag.append(int(regime_diag))
                    mat[cur_len] = zi
                    counts[ci] += 1
                    cur_len += 1
                    admitted += 1
                else:
                    # Evict from the largest cluster, ONLY if incoming cluster is smaller than or equal
                    # to max cluster (or with probability 0.25 to keep buffer mildly fresh).
                    max_c = int(np.argmax(counts))
                    if counts[ci] >= counts[max_c] and self.rng.random() > 0.25:
                        continue
                    victims = [j for j, cl in enumerate(self.clusters) if cl == max_c]
                    # Pick victim with highest similarity to its cluster centroid / buffer neighbors (random tie-break).
                    slot = int(self.rng.choice(victims))
                    old_c = self.clusters[slot]
                    counts[old_c] -= 1
                    self.images[slot] = images_u8[idx]
                    self.embeds[slot] = zi
                    self.clusters[slot] = ci
                    self.regimes_diag[slot] = int(regime_diag)
                    mat[slot] = zi
                    counts[ci] += 1
                    admitted += 1
        else:
            raise ValueError(f"Unknown buffer mode: {self.mode}")

        self.admitted_total += admitted
        self.dedup_rejected_total += dedup_rej
        return {"admitted": admitted, "dedup_rejected": dedup_rej}

    def sample_replay(self, count: int) -> torch.Tensor | None:
        if count <= 0 or len(self.images) == 0:
            return None
        replace = len(self.images) < count
        picks = self.rng.choice(len(self.images), size=count, replace=replace)
        return torch.stack([self.images[int(i)] for i in picks])

    def diagnostics(self) -> dict[str, Any]:
        """Buffer diversity telemetry (label-free rank + pixel-PCA regime entropy)."""
        n = len(self.images)
        if n < 4:
            return {
                "size": n,
                "embed_centered_rank": 0.0,
                "cluster_entropy": 0.0,
                "regime_entropy": 0.0,
                "regime_counts": {},
            }
        mat = torch.stack(self.embeds, dim=0)
        c_rank = float(e202a.measurements.rankme(mat - mat.mean(0)))

        def _entropy(vals: list[int]) -> float:
            _, cnts = np.unique(vals, return_counts=True)
            p = cnts / cnts.sum()
            return float(-(p * np.log(np.maximum(p, 1e-12))).sum())

        reg_vals, reg_cnts = np.unique(self.regimes_diag, return_counts=True)
        return {
            "size": n,
            "embed_centered_rank": c_rank,
            "cluster_entropy": _entropy(self.clusters),
            "regime_entropy": _entropy(self.regimes_diag),
            "regime_counts": {str(int(k)): int(v) for k, v in zip(reg_vals, reg_cnts, strict=True)},
            "admitted_total": self.admitted_total,
            "dedup_rejected_total": self.dedup_rejected_total,
        }


def center_normalize(z: torch.Tensor, ref_mean: torch.Tensor) -> torch.Tensor:
    """Subtract reference mean to remove BDD's shared driving-cone bias, then L2-normalize."""
    return F.normalize(z - ref_mean.unsqueeze(0), dim=1)


def fit_warm_anchors(
    model: torch.nn.Module, loader: ImageLoader, stream: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit C=8 label-free centered cosine k-means anchors on causal block 0 (zero labels).

    Returns (centroids [C, D], ref_origin_imgs [R, 3, 224, 224] uint8) where ref_origin_imgs
    is a 128-image subset of block 0 used solely to track the live encoder's mean origin.
    """
    ids = [i for b in stream["blocks"][0]["batches"] for i in b]
    imgs = loader.decode_uint8(ids)
    raw = embed_uint8(model, imgs)
    ref_imgs = imgs[: min(128, len(imgs))].clone()
    ref_mean = raw[: len(ref_imgs)].mean(dim=0)
    z = center_normalize(raw, ref_mean)
    km = KMeans(n_clusters=NUM_ANCHORS, n_init=10, random_state=2026).fit(z.numpy())
    centers = F.normalize(torch.tensor(km.cluster_centers_, dtype=torch.float32), dim=1)
    return centers, ref_imgs


class FMPC1Evaluator:
    """Computes both label-free health telemetry (online/controllability) and a posteriori probes."""

    def __init__(self, pool: ThreadPoolExecutor, stream: dict[str, Any], smoke: bool = False):
        self.smoke = smoke
        # 1. Fixed disjoint health panel (128 BDD val images from phase-bc/health-panels.json).
        h_files = read_json(HEALTH_PANELS_PATH)
        audit_names = h_files["audit"][: (32 if smoke else 128)]
        self.audit_imgs = torch.stack(
            list(pool.map(e202a.image_tensor, [e202a.DATA / "images" / "100k" / "val" / n for n in audit_names]))
        )
        aug = v2.Compose(
            [
                v2.RandomResizedCrop(224, scale=(0.85, 1.0), antialias=True),
                v2.RandomHorizontalFlip(),
                v2.ColorJitter(0.10, 0.10),
            ]
        )
        n_views = 2 if smoke else 4  # 4 views for fast exact LiDAR & 2-view margin
        self.audit_views: list[torch.Tensor] = []
        with torch.random.fork_rng(devices=[]):
            for v in range(n_views):
                torch.manual_seed(202901 + v)
                imgs_f = self.audit_imgs.float().div_(255.0)
                self.audit_views.append(
                    torch.stack([(aug(x).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8) for x in imgs_f])
                )

        # 2. Disjoint 4x64 visual regime banks (strictly label-free pixel-PCA groups from E203).
        train_root = e202a.DATA / "images" / "100k" / "train"
        self.regime_views: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for g, ids in stream["regime_banks"].items():
            sub = ids[: (16 if smoke else 64)]
            r_imgs = torch.stack(
                list(pool.map(e202a.image_tensor, [train_root / stream["image_names"][str(i)] for i in sub]))
            )
            r_f = r_imgs.float().div_(255.0)
            views = []
            with torch.random.fork_rng(devices=[]):
                for v in range(2):
                    torch.manual_seed(203010 + int(g) * 10 + v)
                    views.append(
                        torch.stack([(aug(x).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8) for x in r_f])
                    )
            self.regime_views[g] = (views[0], views[1])

        # 3. External downstream AuditBank (1,200 val images, 5 tasks, strictly a posteriori!).
        self.audit_bank = e202a.AuditBank(pool)
        if smoke:
            # Fast subset for smoke test only.
            keep = np.arange(min(240, len(self.audit_bank.images)))
            self.audit_bank.images = self.audit_bank.images[keep]
            self.audit_bank.labels = {k: v[keep] for k, v in self.audit_bank.labels.items()}
            self.audit_bank.fit = self.audit_bank.fit[self.audit_bank.fit < len(keep)]
            self.audit_bank.query = self.audit_bank.query[self.audit_bank.query < len(keep)]
            self.audit_bank.classes = {
                task: [
                    lab
                    for lab in np.unique(y).tolist()
                    if lab != "undefined"
                    and (y[self.audit_bank.fit] == lab).sum() >= 3
                    and (y[self.audit_bank.query] == lab).sum() >= 3
                ]
                for task, y in self.audit_bank.labels.items()
            }

        # Reference step-0 anchor embeddings and frozen step-0 linear heads (initialized on first call).
        self.ref_audit_plain: torch.Tensor | None = None
        self.ref_neighbors: torch.Tensor | None = None
        self.frozen_heads: dict[str, tuple[StandardScaler, LogisticRegression, np.ndarray]] = {}

    def _fit_frozen_heads(self, features: torch.Tensor) -> None:
        x_np = features.numpy()
        for task, y in self.audit_bank.labels.items():
            classes = self.audit_bank.classes[task]
            if len(classes) < 2:
                continue
            fit_idx = self.audit_bank.fit[np.isin(y[self.audit_bank.fit], classes)]
            qry_idx = self.audit_bank.query[np.isin(y[self.audit_bank.query], classes)]
            scaler = StandardScaler().fit(x_np[fit_idx])
            clf = LogisticRegression(max_iter=500, C=1.0).fit(scaler.transform(x_np[fit_idx]), y[fit_idx])
            self.frozen_heads[task] = (scaler, clf, qry_idx)

    @torch.no_grad()
    def measure_health(self, model: torch.nn.Module) -> dict[str, Any]:
        """Strictly label-free representation health readout."""
        was_training = model.training
        model.eval()
        try:
            plain = embed_uint8(model, self.audit_imgs)
            views = torch.stack([embed_uint8(model, v) for v in self.audit_views], dim=1)  # [N, V, D]

            if self.ref_audit_plain is None:
                self.ref_audit_plain = plain.clone()
                u0 = F.normalize(plain, dim=1)
                d0 = torch.eye(len(u0), dtype=torch.bool)
                self.ref_neighbors = (u0 @ u0.T).masked_fill(d0, -torch.inf).topk(min(10, len(u0) - 1)).indices

            diag = torch.eye(len(plain), dtype=torch.bool)
            v0, v1 = F.normalize(views[:, 0], dim=1), F.normalize(views[:, 1], dim=1)
            sim = v0 @ v1.T
            neg = sim.masked_fill(diag, -torch.inf)
            margin = sim.diagonal() - torch.maximum(neg.amax(dim=0), neg.amax(dim=1))
            soft_ret = (
                F.log_softmax(sim / 0.1, dim=0).diagonal().exp().mean()
                + F.log_softmax(sim / 0.1, dim=1).diagonal().exp().mean()
            ) * 0.5

            unit = F.normalize(plain, dim=1)
            cur_nbr = (unit @ unit.T).masked_fill(diag, -torch.inf).topk(min(10, len(unit) - 1)).indices
            nbr_overlap = float((cur_nbr[:, :, None] == self.ref_neighbors[:, None, :]).any(dim=2).float().mean())

            p1 = model.projector(views[:, 0].to(DEVICE))
            p2 = model.projector(views[:, 1].to(DEVICE))
            proj_plain = model.projector(plain.to(DEVICE)).cpu()
            alignment = float(
                0.5
                * (
                    F.cosine_similarity(model.predictor(p1), p2).mean()
                    + F.cosine_similarity(model.predictor(p2), p1).mean()
                )
            )
            spec = e202m.lidar(views, regularizer=0.01)

            # Per-regime retrieval margins (label-free pixel-PCA visual groups).
            reg_margins: dict[str, float] = {}
            for g, (rv0, rv1) in self.regime_views.items():
                e0 = F.normalize(embed_uint8(model, rv0), dim=1)
                e1 = F.normalize(embed_uint8(model, rv1), dim=1)
                rs = e0 @ e1.T
                rd = torch.eye(len(e0), dtype=torch.bool)
                rn = rs.masked_fill(rd, -torch.inf)
                rm = rs.diagonal() - torch.maximum(rn.amax(dim=0), rn.amax(dim=1))
                reg_margins[g] = float(rm.mean())

            reg_vals = list(reg_margins.values())
            return {
                "backbone_rank": float(e202a.measurements.rankme(plain)),
                "centered_rank": float(e202a.measurements.rankme(plain - plain.mean(0))),
                "projector_rank": float(e202a.measurements.rankme(proj_plain)),
                "dispersion": float(unit.var(dim=0, unbiased=False).sum()),
                "margin": float(margin.mean()),
                "top1": float((margin > 0).float().mean()),
                "soft_retrieval": float(soft_ret),
                "alignment": alignment,
                "neighbors": nbr_overlap,
                "lidar": float(spec["lidar"]),
                "spectrum_strength": float(spec["spectrum_strength"]),
                "cka_drift": float(max(0.0, 1.0 - e202a.measurements.linear_cka(self.ref_audit_plain, plain))),
                "regime_margins": reg_margins,
                "regime_margin_mean": float(np.mean(reg_vals)),
                "regime_margin_min": float(np.min(reg_vals)),
            }
        finally:
            model.train(was_training)

    @torch.no_grad()
    def measure_probes(self, model: torch.nn.Module) -> dict[str, Any]:
        """A posteriori downstream evaluation: 5 tasks x (refit linear, kNN, frozen-head linear)."""
        was_training = model.training
        model.eval()
        try:
            feats = embed_uint8(model, self.audit_bank.images)
            if not self.frozen_heads:
                self._fit_frozen_heads(feats)
            scores: dict[str, float] = {}
            lin_vals, knn_vals, frz_vals = [], [], []
            x_np = feats.numpy()
            for task, y in self.audit_bank.labels.items():
                classes = self.audit_bank.classes[task]
                if len(classes) < 2:
                    continue
                fit_idx = self.audit_bank.fit[np.isin(y[self.audit_bank.fit], classes)]
                qry_idx = self.audit_bank.query[np.isin(y[self.audit_bank.query], classes)]
                support = (feats[fit_idx], y[fit_idx])
                testing = (feats[qry_idx], y[qry_idx])

                p_lin, t_lin = e202a.measurements.linear_predict(lambda z: z, support, testing)
                s_lin = float(balanced_accuracy_score(t_lin, p_lin))
                scores[f"{task} linear"] = s_lin
                lin_vals.append(s_lin)

                p_knn, t_knn = e202a.measurements.knn_predict(lambda z: z, support, testing)
                s_knn = float(balanced_accuracy_score(t_knn, p_knn))
                scores[f"{task} kNN"] = s_knn
                knn_vals.append(s_knn)

                if task in self.frozen_heads:
                    scaler, clf, f_qry = self.frozen_heads[task]
                    p_frz = clf.predict(scaler.transform(x_np[f_qry]))
                    s_frz = float(balanced_accuracy_score(y[f_qry], p_frz))
                    scores[f"{task} frozen_linear"] = s_frz
                    frz_vals.append(s_frz)

            scores["mean_linear"] = float(np.mean(lin_vals)) if lin_vals else 0.0
            scores["mean_knn"] = float(np.mean(knn_vals)) if knn_vals else 0.0
            scores["mean_frozen_linear"] = float(np.mean(frz_vals)) if frz_vals else 0.0
            return scores
        finally:
            model.train(was_training)


def execute_macro_block(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    buf: StreamingFilterBuffer,
    loader: ImageLoader,
    block_info: dict[str, Any],
    action: dict[str, Any],
    ref_origin_imgs: torch.Tensor,
    *,
    aug_seed_base: int,
    select_seed: int,
) -> dict[str, Any]:
    """Execute one macro-block (32 arriving minibatches) under macro-filter action u_k.

    Order is strictly causal:
    1) Decode arriving block images (with realistic camera jitter on dwell blocks).
    2) Score incoming frames pre-update using live centered encoder & buffer embeddings (label-free).
    3) Select which current frames/batches to train on according to action (uniform vs steered).
    4) Execute `updates` SimSiam steps (mixing current + replay from buffer, matched batch size 32).
    5) Ingest arriving frames into bounded buffer according to action['filter'].
    """
    t0 = perf_counter()
    batches_ids: list[list[int]] = block_info["batches"]
    jittered: list[bool] = block_info["jittered"]
    regime_diag = int(block_info["regime"])
    n_batches = len(batches_ids)

    # Decode entire macro-block once on CPU (1024 uint8 imgs = ~154 MiB RAM, very fast!).
    decoded_batches = [
        loader.decode_uint8(ids, jitter=jit, seed=20260000 + block_info["block"] * 1000 + b_i)
        for b_i, (ids, jit) in enumerate(zip(batches_ids, jittered, strict=True))
    ]
    all_imgs = torch.cat(decoded_batches, dim=0)  # [N_block, 3, 224, 224] uint8
    t_decode = perf_counter() - t0

    # Pre-update label-free centered embedding + scoring (1 fp16 no-grad pass).
    t_f0 = perf_counter()
    ref_mean = embed_uint8(model, ref_origin_imgs).mean(dim=0)
    if buf.images:
        buf_raw = embed_uint8(model, torch.stack(buf.images, dim=0))
        buf_z = center_normalize(buf_raw, ref_mean)
        buf.embeds = [buf_z[i] for i in range(len(buf_z))]
    z_unit = center_normalize(embed_uint8(model, all_imgs), ref_mean)
    scores, telemetry = buf.score_candidates(z_unit, alpha=float(action["alpha"]))
    t_filter = perf_counter() - t_f0

    updates_req = min(int(action["updates"]), n_batches)
    replay_ratio = float(action["replay"])
    filter_mode = str(action["filter"])
    buf.set_mode(filter_mode)

    # Note: on the very first block when buffer is empty, ingest first batch into buffer before replay
    # or fall back to pure current for steps while buffer is empty.
    sel_rng = np.random.default_rng(select_seed)
    n_rep_per_step = int(round(BATCH_SIZE * replay_ratio))
    n_cur_per_step = BATCH_SIZE - n_rep_per_step

    losses: list[float] = []
    grad_norms: list[float] = []
    t_train = 0.0

    if updates_req > 0:
        if filter_mode == "uniform":
            # Uniformly spaced/random current slots from arriving batches.
            chosen_batches = np.sort(sel_rng.choice(n_batches, size=updates_req, replace=False))
            cur_slots = []
            for b_i in chosen_batches:
                start = int(b_i) * BATCH_SIZE
                if n_cur_per_step == BATCH_SIZE:
                    cur_slots.append(np.arange(start, start + BATCH_SIZE))
                else:
                    pick = sel_rng.choice(BATCH_SIZE, size=n_cur_per_step, replace=False)
                    cur_slots.append(start + pick)
        elif filter_mode == "cov_dedup":
            # Rank all arriving frames by steerable alpha * coverage + (1 - alpha) * novelty!
            # Take top `updates_req * n_cur_per_step` frames, then shuffle into minibatches so
            # BatchNorm sees well-mixed current frames.
            need_cur = updates_req * max(1, n_cur_per_step)
            top_idx = np.argsort(-scores, kind="stable")[:need_cur]
            sel_rng.shuffle(top_idx)
            cur_slots = [
                top_idx[s * n_cur_per_step : (s + 1) * n_cur_per_step] for s in range(updates_req)
            ]
        else:
            raise ValueError(f"Unknown filter mode: {filter_mode}")

        t_tr0 = perf_counter()
        for step_i, c_idx in enumerate(cur_slots):
            cur_u8 = all_imgs[c_idx]
            if n_rep_per_step > 0 and len(buf.images) >= 8:
                rep_u8 = buf.sample_replay(n_rep_per_step)
                assert rep_u8 is not None
                step_u8 = torch.cat([cur_u8, rep_u8], dim=0)
            else:
                # Buffer empty (block 0): top up from arriving block so batch size is always 32.
                if len(cur_u8) < BATCH_SIZE:
                    extra = sel_rng.choice(len(all_imgs), size=BATCH_SIZE - len(cur_u8), replace=False)
                    step_u8 = torch.cat([cur_u8, all_imgs[extra]], dim=0)
                else:
                    step_u8 = cur_u8
            batch_f = step_u8.to(DEVICE, non_blocking=True).float().div_(255.0)
            loss_val, gnorm = e202a.train(
                model, optimizer, scaler, batch_f, aug_seed_base + step_i, native=False
            )
            losses.append(loss_val)
            grad_norms.append(gnorm)
        torch.cuda.synchronize()
        t_train = perf_counter() - t_tr0

    # Ingest arriving block into bounded buffer (strictly causal: available for NEXT block's replay).
    t_ing0 = perf_counter()
    ingest_stats = buf.ingest_block(all_imgs, z_unit, regime_diag)
    t_filter += perf_counter() - t_ing0

    return {
        "block": int(block_info["block"]),
        "regime": regime_diag,
        "mode": block_info["mode"],
        "action": dict(action),
        "updates": updates_req,
        "mean_loss": float(np.mean(losses)) if losses else None,
        "mean_grad_norm": float(np.mean(grad_norms)) if grad_norms else None,
        "telemetry": telemetry,
        "ingest": ingest_stats,
        "buffer": buf.diagnostics(),
        "seconds_decode": t_decode,
        "seconds_filter": t_filter,
        "seconds_train": t_train,
    }
