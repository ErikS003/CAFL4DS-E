# What health feedback changes at matched estimated compute

R5 redistributed training on P1.2.1 at both compute prices. It allocated a smaller share of its updates to daytime and a larger share to night in **all five pairs**, while using roughly 96.5% and 92.6% of the R4 gradient updates at health costs 0.75 and 1.00, respectively. The saved trajectories establish the change in *when* training occurs. They leave its contribution to final downstream performance unresolved.

Each pair uses the same stream and seed, the same 128-frame scoring setup, and a no-health cost selected from the estimated compute budget without looking at downstream scores. The estimates match within 2.57%. Intervals in brackets are paired 95% Student-t intervals across five seeds. The two-arm trajectory ribbons show intervals for each arm separately. The focused redistribution and equal-update figures show paired intervals. Task and trajectory comparisons are exploratory and the intervals are pointwise.

[Learning trajectories on P1.2.1](p121_trajectories.png) · [Learning trajectories on s16](s16_trajectories.png) · [Individual paired downstream effects](paired_endpoints.png) · [Full tables](tables.md)

## The controller moves updates later on P1.2.1

| Health cost | Total updates R5 / R4 | Δ daytime updates | Δ dusk updates | Δ night updates | Δ night share [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.75 | 712.0 / 737.6 | −77.6 | +12.0 | +40.0 | +5.67 pp [+0.27, +11.06] |
| 1.00 | 371.2 / 400.8 | −34.4 | −1.6 | +6.4 | +3.74 pp [+1.18, +6.29] |

At 0.75, the two arms were active on all 55 blocks and chose different counts on about 29 blocks per seed. The mean update occurred 2.69 blocks later in R5 [0.79, 4.60]. After scaling each schedule to the same total, 13.3% of the budget would have to move between blocks to turn one schedule into the other. The equivalent fraction was 8.9% at 1.00, with a 1.19-block delay [0.88, 1.49]. The 0.75 shift came chiefly from clear and partly cloudy daytime. Clear night received the largest absolute increase. The tables also show smaller shifts between weather regimes within daytime. Counts describe the regime of the arriving block. Mixed blocks and replay make the regimes of individual training frames a separate question.

On s16, both arms skipped all seven dwell blocks per seed at both costs. The differences come from how they trained on fresh blocks. At 0.75, R5 averaged 3.2 more updates on fresh night blocks and 8.0 fewer on fresh overcast blocks, with wide paired intervals. The time-weighted average update happened slightly earlier in R5. The strong P1.2.1 timing pattern is therefore specific to the long day-to-night stream in this evaluation. [Focused P1.2.1 redistribution figure](p121_redistribution.png)

## Redistribution is a plausible contributor, with limited support as an explanation

At 0.75, R5 entered the night phase about 66 updates behind R4 and finished about 26 behind. Its mean kNN advantage was already +0.95 pp by block 25, before night, and +0.49 pp by block 30. From block 30 to the endpoint, the paired kNN advantage changed by only +0.07 pp [−1.62, +1.76]. The five-seed rank associations between extra night share and endpoint FT20 (ρ = 0.70, permutation p = 0.233) and kNN (ρ = 0.60, p = 0.350) are suggestive and imprecise. At 1.00, the same shift toward night coexisted with a mean FT20 difference of −0.48 pp. FT20 was assessed at Step 0 and the endpoint, so it cannot locate the gains or losses within the stream.

Different update counts also change which frames are trained on and how the replay buffer evolves. The present comparison measures the combined effect of those changes. To isolate the schedule mechanism, replay the two recorded block schedules with the same learner, frame-selection rules, and matched total updates. A further schedule that exchanges only the day/night allocation could test whether that shift accounts for the result.

## Geometry and backward compatibility

| Stream and health cost | Endpoint Δ CKA drift [95% CI] | Endpoint Δ cRank [95% CI] | Δ cRank at equal updates [95% CI] |
| --- | ---: | ---: | ---: |
| P1.2.1 · 0.75 | −0.034 [−0.256, +0.189] | −4.54 [−11.91, +2.83] | −8.29 [−15.42, −1.16] |
| P1.2.1 · 1.00 | −0.003 [−0.090, +0.084] | −0.40 [−5.16, +4.36] | −1.25 [−3.63, +1.13] |
| s16 · 0.75 | −0.009 [−0.028, +0.010] | +1.98 [+0.74, +3.22] | +1.40 [−0.12, +2.92] |
| s16 · 1.00 | ≈0 [−0.015, +0.015] | +0.59 [−0.14, +1.32] | −0.17 [−0.92, +0.58] |

The geometry evidence is stream-dependent. All CKA drift intervals include zero, both at the endpoint and at equal updates. At 0.75, R5 finished with higher cRank in all five s16 pairs. The advantage weakened after aligning on update count. On P1.2.1 at 0.75, the later-stream cRank was lower with R5. Its equal-update contrast was negative in all five seeds. These equal-update comparisons interpolate between recorded measurements at the largest update count available in both arms. Equal update counts can occur at different points in the stream. The comparison controls update count while retaining the different stream exposure. Trajectory plots use common checkpoints where both arms have a recorded geometry measurement for the current model, so the geometry panels can have fewer points than the probe panels. [Equal-update geometry figure](equal_update_geometry.png)

The backward-compatibility check applies the Step-0 linear heads, including their original feature scaling, to the evolving backbone. Both arms lost roughly **16–25 pp** from their own Step-0 scores across the four conditions, depending on stream and cost. All four paired frozen-head intervals include zero. The data support substantial feature incompatibility after adaptation in both arms and leave any protection from health feedback unresolved.

## Downstream consistency and task differences

All 12 aggregate downstream confidence intervals include zero. At 0.75, the clearest pairwise directions were P1.2.1 refit linear and kNN, and s16 FT20 and kNN, each favoring R5 in four of five seeds. The P1.2.1 kNN mean was +0.56 pp [−2.30, +3.42]. Seed 5 was −3.05 pp, while seed 3 was +2.89 pp. On s16, the mean FT20 difference was +0.37 pp [−0.42, +1.16]. The positive mean s16 linear result at 0.75 was driven by seed 5 (+1.81 pp), with the other four pairs slightly negative. The 1.00 aggregate effects were small and mixed.

The task breakdown suggests specific hypotheses. At 0.75, lighting had the largest positive mean FT20 difference on P1.2.1 (+1.95 pp), alongside a traffic-light FT20 decline (−2.04 pp). On s16, traffic-light FT20 (+1.13 pp) and kNN (+1.52 pp) were the clearest positive means. At 1.00 on P1.2.1, pedestrian kNN rose (+1.35 pp) and scene FT20 fell (−1.65 pp). These task estimates are exploratory. Each uses the full audit bank for that task. The logs do not resolve task performance specifically on nighttime audit frames. [Per-seed and per-task intervals](tables.md)

## The estimate matches closely, but measured times diverge

The matching formula charges 0.715 seconds per update, a common reference/scoring cost within each stream, and an R5 monitoring allowance of about 0.372 seconds per active block. This lets R4 spend a few more updates at the same estimated cost. The logs also time a broader research health audit, which is much more expensive than that allowance. For example, P1.2.1 R5 logged about 3.1 seconds per active block on the RTX 2080 and 5.1 on the T4 for this audit. R4 also logs health audits at probe checkpoints for evaluation.

At 1.00, both arms ran on the same GPU in all five pairs per stream. R5 spent 6.1% less time on logged phases shared by both methods on P1.2.1 and 5.5% less on s16. Adding the recorded health audits reversed the comparison to **37.1% more** and **21.2% more** phase time, respectively. Runner wall time was **21.3% more** and **7.3% more**. For 0.75 only two pairs per stream share hardware, so the same-GPU audit there is descriptive. These pairs support estimated-compute matching. A same-device run with a deployment-only CKA/cRank readout would be needed for measured latency matching. [Timing components and per-seed gaps](tables.md#timing-audit)

## Where to spend the next runs

Keep the five-seed results as the paired sensitivity analysis. The repeated timing shift justifies a targeted schedule-replay ablation. The downstream intervals and seed variability give little reason to expand both cost settings wholesale. To test generalization, prioritize a new stream with a disjoint image or clip set. All five P1.2.1 seeds use the same 55,615 image filenames in different stream orders. Rebuilding the s16 stream manifests found that about **95%** of their unique input filenames also occur in P1.2.1. s16 supplies a distinct dwell schedule on the same underlying source and is a complementary stress test. [Image overlap audit](stream_overlap.json)

## Reproduce the analysis

Run the following command from the [follow-up directory](../../README.md). The figures and paired tables use NumPy, SciPy, Matplotlib, and the shipped JSON receipts. The saved image-overlap audit is linked above.

```text
python analyze_compute_matched_trajectories.py
```

[Machine-readable per-seed endpoints, block schedules, sampled trajectories, and timings](analysis_data.json)
