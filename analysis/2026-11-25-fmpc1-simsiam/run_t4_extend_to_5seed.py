"""Auto-Chained Overnight Tesla T4 Extension: Seeds 4 & 5 ONLY (Zero Re-Runs of Seeds 1-3!).

Extends our distilled `sat = 1, c = 0.75, M = 128` suite from 3 seeds -> 5 full paired seeds
on BOTH `s16` and `P1.2.1` (remember Full Pass 0% Replay already has 5/5 seeds on both streams!):

Per (stream, seed) in [(s16, 4), (s16, 5), (P121, 4), (P121, 5)]:
  1. r5_nosat_c0p75  (Ours: Health-Guided, sat=1, c=0.75, M=128)   -> ablations_abc/{fold}_s{sd}/
  2. r4_nosat_c0p75  (Ours w/o Health,     sat=1, c=0.75, M=128)   -> ablations_abc/{fold}_s{sd}/
  3. full_replay50   (Full Pass + 50% Uniform Replay)              -> main_3seed_c0p75/{fold}_s{sd}/
  4. rand_upd_rep0   (Randomly-Spread Real Stream, U=U_R5,   0%)   -> main_3seed_c0p75/{fold}_s{sd}/
  5. rand_comp_rep0  (Randomly-Spread Real Stream, U=U_comp, 0%)   -> main_3seed_c0p75/{fold}_s{sd}/
  6. rand_upd_rep50  (Randomly-Spread Real Stream, U=U_R5,  50%)   -> main_3seed_c0p75/{fold}_s{sd}/
  7. rand_comp_rep50 (Randomly-Spread Real Stream, U=U_comp,50%)   -> main_3seed_c0p75/{fold}_s{sd}/
  8. iid_upd_match   (Offline IID Shuffled,        U=U_R5)         -> main_3seed_c0p75/{fold}_s{sd}/
  9. iid_comp_match  (Offline IID Shuffled,        U=U_comp)       -> main_3seed_c0p75/{fold}_s{sd}/

Shares a single M=128 bundle load per (stream, seed). All saves are atomic skip-if-exists (zero .pt).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gc
import os
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import torch

import fmpc1_core as core
import run_main_3seed_c0p75_baselines as mb
import run_rand_spread_3seed as rs
import run_t4_final_consolidation_5seed as fin
import run_t4_overnight_ablations_abc as abc


def extend_seed(stream_tag: str, seed: int) -> None:
    fold = "s16" if stream_tag == "s16" else "p121"
    pe = 2 if stream_tag == "s16" else 5
    abc_dir = abc.OUT_ABC / f"{fold}_s{seed}"
    main_dir = mb.OUT_MAIN / f"{fold}_s{seed}"

    abc_needed = ("r5_nosat_c0p75", "r4_nosat_c0p75")
    main_needed = (
        "full_replay50",
        "rand_upd_rep0", "rand_comp_rep0", "rand_upd_rep50", "rand_comp_rep50",
        "iid_upd_match", "iid_comp_match",
    )
    need_abc = not all((abc_dir / f"{n}.json").exists() for n in abc_needed)
    need_main = not all((main_dir / f"{n}.json").exists() for n in main_needed)
    if not (need_abc or need_main):
        print(f"[{stream_tag} s{seed}] All 9 extension arms already complete — skipping.", flush=True)
        return

    with ThreadPoolExecutor(max_workers=4) as pool:
        if need_abc:
            bundle = fin.load_subsampled_seed_bundle(pool, stream_tag, seed)
            stream, s_idx, z_sub, t_zref, loader, ev, plant, init_h, init_p, init_ft, tau = bundle
            common_ab = dict(
                stream_tag=stream_tag, seed=seed, stream=stream, sub_idx_by_blk=s_idx, z_sub_by_blk=z_sub,
                t_zref_gpu=t_zref, loader=loader, evaluator=ev, initial_plant=plant,
                init_h=init_h, init_p=init_p, init_ft=init_ft, tau_dedup=tau, probe_every=pe,
            )
            abc.run_ablation_arm(
                out_path=abc_dir / "r5_nosat_c0p75.json", arm_name="r5_nosat_c0p75",
                use_health=True, cold_start=False, use_sat_scale=False, compute_cost=0.75, **common_ab,
            )
            gc.collect(); torch.cuda.empty_cache()
            abc.run_ablation_arm(
                out_path=abc_dir / "r4_nosat_c0p75.json", arm_name="r4_nosat_c0p75",
                use_health=False, cold_start=False, use_sat_scale=False, compute_cost=0.75, **common_ab,
            )
            del s_idx, z_sub, common_ab
            gc.collect(); torch.cuda.empty_cache()
        else:
            stream, loader, ev, plant, init_h, init_p, init_ft = mb.load_light_seed_bundle(pool, stream_tag, seed)

        u_r5, u_comp, ovh_s, n_act = mb.get_r5_targets(stream_tag, seed)
        common_lt = dict(
            stream_tag=stream_tag, seed=seed, stream=stream, loader=loader, evaluator=ev,
            initial_plant=plant, init_h=init_h, init_p=init_p, init_ft=init_ft, probe_every=pe,
        )

        # 1) Full Pass + 50% Uniform Replay
        mb.run_full_replay50(out_path=main_dir / "full_replay50.json", **common_lt)
        gc.collect(); torch.cuda.empty_cache()

        # 2) Randomly-Spread Streaming (0% & 50% replay; Update- & Compute-Matched)
        rand_specs = [
            ("rand_upd_rep0",   u_r5,   False, {"r5_ref_updates": u_r5, "r5_active_blocks": n_act}),
            ("rand_comp_rep0",  u_comp, False, {"r5_ref_updates": u_r5, "r5_active_blocks": n_act, "r5_ovh_s_rtx2080": ovh_s}),
            ("rand_upd_rep50",  u_r5,   True,  {"r5_ref_updates": u_r5, "r5_active_blocks": n_act}),
            ("rand_comp_rep50", u_comp, True,  {"r5_ref_updates": u_r5, "r5_active_blocks": n_act, "r5_ovh_s_rtx2080": ovh_s}),
        ]
        for arm_name, u_tgt, use_rep, meta in rand_specs:
            rs.run_rand_spread_arm(
                out_path=main_dir / f"{arm_name}.json", arm_name=arm_name,
                target_updates=u_tgt, use_replay50=use_rep, meta_extra=meta, **common_lt,
            )
            gc.collect(); torch.cuda.empty_cache()

        # 3) Offline IID Shuffled (Update- & Compute-Matched)
        mb.run_iid_shuffled(
            out_path=main_dir / "iid_upd_match.json", arm_name="iid_upd_match",
            target_updates=u_r5, meta_extra={"r5_ref_updates": u_r5, "r5_active_blocks": n_act}, **common_lt,
        )
        gc.collect(); torch.cuda.empty_cache()
        mb.run_iid_shuffled(
            out_path=main_dir / "iid_comp_match.json", arm_name="iid_comp_match",
            target_updates=u_comp,
            meta_extra={"r5_ref_updates": u_r5, "r5_active_blocks": n_act, "r5_ovh_s_rtx2080": ovh_s},
            **common_lt,
        )

        del stream, loader, ev, plant, common_lt
        gc.collect(); torch.cuda.empty_cache()


def main() -> None:
    core.set_determinism()
    torch.set_num_threads(1)
    t_all = perf_counter()
    print(
        f"Starting T4 5-Seed Extension (Seeds 4 & 5 ONLY) at {datetime.now().isoformat(timespec='seconds')} "
        f"on {torch.cuda.get_device_name(0)}",
        flush=True,
    )
    for st, sd in [("s16", 4), ("s16", 5), ("P121", 4), ("P121", 5)]:
        extend_seed(st, sd)
    print(f"\nT4_EXTEND_5SEED_DONE in {(perf_counter() - t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
