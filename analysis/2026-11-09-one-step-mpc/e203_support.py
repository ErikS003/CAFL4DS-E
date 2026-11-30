"""Frozen design, causal stream construction, and live reporting for E203."""
import base64
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from dateutil.tz import gettz
from PIL import Image

import e202d_metrics as m

a, b = m.a, m.b
OUT = a.OUT / 'e203'
OLD = a.OUT / 'phase-e' / 'layer-frontier'
NOTEBOOK = a.NOTEBOOK.with_name('203_o3_encoder_plasticity.ipynb')
SEEDS = (1, 2, 3)
A_ARMS = ('late4', 'late8', 'full', 'full-cost-late4', 'full-cost-late8', 'aggressive-periodic', 'aggressive-freeze')
B_ARMS = ('skip', *A_ARMS)
C_ACTIONS = ('skip', 'late4', 'late8', 'full')
PATTERN = (0, 1, 0, 2, 1, 3, 0)
BLOCK = 96
SWITCH = 212
C_STATES = (64, 95, 104, 200)
C_READS = (0, 8, 16, 32)
TZ = gettz('Europe/Stockholm')


def now():
    return datetime.now(TZ)


def design():
    return dict(version=2, seeds=list(SEEDS), stage_a_arms=list(A_ARMS), stage_b_arms=list(B_ARMS),
                stage_a_steps=1693, stage_a_readouts=[0, 100, 212, 423, 846, 1269, 1693],
                lr=3e-5, aggressive_lr=9e-5, layer_decay=.75, switch_minibatch=SWITCH,
                compute_matching='Uniform runtime-credit intermittent full updates. Off minibatches skip the entire learner, including heads. '
                'Per-seed training+decode budgets come from NEW deterministic continuous Late4/Late8 runs. '
                'Timing, never health or labels, determines the enabled steps. Report realized frequencies and runtime error; tolerance 5%. '
                'Calibration, health, external probes, checkpoint IO and total wall time reported separately.',
                prior_continuous='E202E.2 seeds1–3 are context only. Continuous arms are rerun with deterministic kernels; do not pool old/new outcomes.',
                numerical_control='CUBLAS_WORKSPACE_CONFIG=:4096:8; cudnn benchmark=False, deterministic=True; '
                'torch.use_deterministic_algorithms(True). Identical-RNG full-update roundtrip must be bit-exact before training.',
                rng='Original-walk controls: 202502000 + seed*100000 + minibatch. Shift rollouts: 203200000 + seed*100000 + minibatch. '
                'Branches: 203300000 + seed*100000 + draw*10000 + absolute_minibatch; no action term.',
                shifted_pattern=list(PATTERN), shifted_block=BLOCK, shifted_steps=len(PATTERN)*BLOCK,
                grouping='Four equal-count bins of first principal component of standardized 64px RGB/contrast/edge statistics. '
                'No BDD attribute labels in regime assignment. Inherited BDD cohort/reservations are explicitly retained. '
                'Distinct training images on each return; causal history only; no replay in E203, as in the source layer frontier.',
                regime_banks='64 untouched images/group, held out by filename clip prefix; evaluation only, unavailable to policy features.',
                source_policy='Late8, fixed before new outcomes; not selected with downstream labels.',
                branch_states=list(C_STATES), branch_actions=list(C_ACTIONS), branch_draws=3,
                branch_steps=32, branch_readouts=list(C_READS), total_branches=144,
                continuation='None. All primary safety and utility outcomes refer to the 32-minibatch intervention.',
                external_branch_states=[104, 200], external_branch_outcomes=72,
                semantic_diagnostic='Mean of five fixed linear balanced-accuracy tasks; task-wise and kNN results also reported. '
                'Semantic oracle is an offline diagnostic, never an action rule or tuning signal.',
                oracle='Leave-one-draw-out selection, held-out-draw evaluation; also leave-one-seed-out best fixed action. '
                'Seed is the independent unit; intervals from three seeds are descriptive and imprecise.',
                gates='A: measured cost controls within 5% on every seed, finite reference health. '
                'B: frozen-encoder regime MMD exceeds within-regime split null and Late8 remains finite/noncollapsed '
                '(centered rank and normalized dispersion >=20% of initialization). '
                'These are setting-validity gates, not evidence of adaptive benefit. C establishes available oracle benefit.',
                no_predictor='No automatic predictor search or controller deployment. Ridge remains the next candidate if repeatable oracle gains exist.',
                labels='External assessment and offline semantic oracle only. No labels in stream construction, action selection, feature inputs or tuning.',
                storage='One durable rolling learner/optimizer/AMP checkpoint; JSON results retained. Source states reconstructed on resume. '
                'No hundreds of permanent model snapshots.',
                exploratory=True, fresh_confirmation_seeds='7–9 remain reserved; these development seeds are not a confirmation study.')


def register():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/'design.json'
    expected = design()
    if path.exists():
        if a.read(path) != expected:
            raise ValueError('E203 design changed on resume; use a new output directory')
    else:
        a.atomic(path, expected)
        a.atomic(OUT/'provenance.json', dict(created=now().isoformat(),
                 design_sha256=sha256(path.read_bytes()).hexdigest(),
                 sources={p.name: sha256(p.read_bytes()).hexdigest() for p in
                          (Path(__file__), Path(__file__).with_name('run_e203.py'))}))


def image_stats(path):
    with Image.open(path) as im:
        x = np.asarray(im.convert('RGB').resize((64, 64)), dtype=np.float32)/255.
    y = x.mean(2)
    return np.r_[x.mean((0, 1)), x.std((0, 1)), y.std(), (y < .15).mean(),
                 np.abs(np.diff(y, axis=0)).mean(), np.abs(np.diff(y, axis=1)).mean()]


def prepare_stream(index, pool):
    """Freeze disjoint returns, banks, and per-seed streams before training."""
    path = OUT/'stream.json'
    if path.exists():
        return a.read(path)
    originals = {seed: [int(i) for batch in index.stream(seed) for i in batch.images] for seed in SEEDS}
    eligible = set.intersection(*(set(x) for x in originals.values()))
    # The original stream excludes canary/selection/well images. Explicitly also
    # remove the head-settling pool from seed0, which has different reservations.
    settling = index.stream(0)
    well = getattr(settling, '_well_indices', ())
    eligible.difference_update(int(i) for i in well)
    ordered = np.array(sorted(eligible), dtype=int)
    stats = np.array(list(pool.map(image_stats, (index.paths[i] for i in ordered))))
    standardized = (stats-stats.mean(0))/np.maximum(stats.std(0), 1e-6)
    _, _, vt = np.linalg.svd(standardized, full_matrices=False)
    axis = vt[0]
    if axis[0] < 0:
        axis = -axis
    projection = standardized @ axis
    bins = np.empty(len(ordered), dtype=int)
    for group, positions in enumerate(np.array_split(np.argsort(projection, kind='stable'), 4)):
        bins[positions] = group
    membership = dict(zip(ordered.tolist(), bins.tolist(), strict=True))
    banks, excluded_prefixes = {}, set()
    rng = np.random.default_rng(203001)
    for group in range(4):
        selected = []
        candidates = ordered[bins == group]
        for image in rng.permutation(candidates):
            prefix = index.paths[image].stem.split('-')[0]
            if prefix in excluded_prefixes:
                continue
            selected.append(int(image)); excluded_prefixes.add(prefix)
            if len(selected) == 64:
                break
        if len(selected) != 64:
            raise ValueError('Insufficient disjoint regime-bank prefixes')
        banks[str(group)] = selected
    streams, counts = {}, {}
    for seed in SEEDS:
        groups = {g: [i for i in originals[seed] if i in membership and membership[i] == g
                      and index.paths[i].stem.split('-')[0] not in excluded_prefixes] for g in range(4)}
        counts[str(seed)] = {str(g): len(v) for g, v in groups.items()}
        used, sequence = {g: 0 for g in groups}, []
        for group in PATTERN:
            start = used[group]; part = groups[group][start:start+BLOCK*32]
            if len(part) != BLOCK*32:
                raise ValueError(f'Regime {group} cannot provide distinct images for all returns: {counts}')
            sequence.extend(part); used[group] += len(part)
        assert len(sequence) == len(set(sequence)), 'A return reused a training image'
        assert not set(sequence).intersection(i for values in banks.values() for i in values)
        streams[str(seed)] = [sequence[i:i+32] for i in range(0, len(sequence), 32)]
    result = dict(pattern=list(PATTERN), block=BLOCK, streams=streams, banks=banks, available_counts=counts,
                  image_names={str(i): index.paths[i].name for i in ordered},
                  statistics_mean=stats.mean(0).tolist(), statistics_sd=stats.std(0).tolist(), pca_axis=axis.tolist(),
                  group_counts={str(g): int((bins == g).sum()) for g in range(4)},
                  bank_prefix_exclusion=True, duplicate_training_images=0,
                  cohort_caveat='Uses the inherited scene-filtered, metadata-ordered BDD cohort; new visual groups use pixels only.')
    a.atomic(path, result)
    a.atomic(OUT/'stream-fingerprint.json', dict(sha256=sha256(path.read_bytes()).hexdigest(),
             registered_before_shift_training=True))
    return result


def mmd(x, y, bandwidth=None):
    """Biased RBF MMD², including diagonal terms; median reference bandwidth."""
    x, y = x.double(), y.double()
    if bandwidth is None:
        distances = torch.pdist(y).square()
        bandwidth = max(float(distances.median()), 1e-8)
    kernel = lambda left, right: torch.exp(-torch.cdist(left, right).square()/(2*bandwidth))
    value = kernel(x, x).mean()+kernel(y, y).mean()-2*kernel(x, y).mean()
    return max(0., float(value)), bandwidth


def summarize(rows):
    keys = ('rank', 'centered_rank', 'dispersion', 'lidar', 'margin', 'neighbors', 'alignment', 'projector_rank')
    t = np.array([row['cursor'] for row in rows])
    if len(t) < 2 or t[-1] == t[0]:
        return {k: rows[-1]['banks']['audit'][k] for k in keys}
    return {k: float(np.trapezoid([r['banks']['audit'][k] for r in rows], t)/(t[-1]-t[0])) for k in keys}


class Progress:
    def __init__(self):
        self.timing = dict(full=.49, late4=.28, late8=.38, health=7., external=5., regime=3., features=15.)
        if (OUT/'timing.json').exists():
            self.timing.update(a.read(OUT/'timing.json'))

    def observed(self, kind, seconds):
        self.timing[kind] = .85*self.timing.get(kind, seconds)+.15*seconds

    def publish(self, stage, cursor=0, total=0, state='running', error=None):
        import os
        remaining_a = remaining_b = 0.
        for seed in SEEDS:
            for arm in A_ARMS:
                if not (OUT/'a'/f'result-{seed}-{arm}.json').exists():
                    fraction = .564 if arm.endswith('late4') else .771 if arm.endswith('late8') else .35
                    if arm in ('late4','late8','full'):
                        fraction={'late4':.564,'late8':.771,'full':1.}[arm]
                    remaining_a += 1693*fraction*self.timing['full']+7*(self.timing['health']+self.timing['external'])
            for arm in B_ARMS:
                if not (OUT/'b'/f'result-{seed}-{arm}.json').exists():
                    cost = self.timing.get(arm, self.timing['full']*(.564 if arm.endswith('late4') else .771 if arm.endswith('late8') else .5))
                    remaining_b += 672*(0 if arm == 'skip' else cost)+22*(self.timing['health']+4*self.timing['regime'])+8*self.timing['external']
        done = len(list((OUT/'c').glob('branch-*.json'))) if (OUT/'c').exists() else 0
        remaining_c = (144-done)*(32*.32+4*(self.timing['health']+4*self.timing['regime']))+max(0,72-done/2)*self.timing['external']+12*self.timing['features']
        remaining = max(0., remaining_a+remaining_b+remaining_c)
        if state in ('complete', 'gated'):
            remaining = 0
        stamp = now()
        status = dict(state=state, stage=stage, cursor=cursor, total=total, pid=os.getpid(), error=error,
                      updated=stamp.isoformat(), eta_seconds=remaining,
                      eta_finish=(stamp+timedelta(seconds=remaining)).isoformat(),
                      eta_caveat='Conditional A+B+C estimate; includes monitoring and selected external probes. '
                      'Full-arm estimates remain until each trajectory completes; stage gates may stop the run.',
                      remaining_a_seconds=remaining_a, remaining_b_seconds=remaining_b, remaining_c_seconds=remaining_c,
                      completed_a=len(list((OUT/'a').glob('result-*.json'))) if (OUT/'a').exists() else 0,
                      completed_b=len(list((OUT/'b').glob('result-*.json'))) if (OUT/'b').exists() else 0,
                      completed_c=done)
        a.atomic(OUT/'status.json', status); a.atomic(OUT/'timing.json', self.timing)
        notebook(status)
        print(f'{state}: {stage} {cursor}/{total}; conditional ETA {status["eta_finish"]}', flush=True)


def notebook(status):
    cells = []
    def md(identity, text):
        cells.append(dict(cell_type='markdown', id=identity, metadata={}, source=text.splitlines(keepends=True)))
    md('title', '# E203 — Allocating encoder plasticity under changing distributions\n\n'
       'Does selecting which transformer blocks adapt offer useful choices beyond intermittent full training? '
       'This is a staged development study. It does not assume a controller is needed.\n')
    md('status', f'**{status["state"].upper()} · {status["stage"]}** — {status["cursor"]}/{status["total"]} minibatches.  \n'
       f'Updated: {status["updated"]}. Worker PID {status["pid"]}.  \n'
       f'**Conditional whole-run ETA: {status["eta_finish"]}** (Stockholm).  \n'
       f'New A trajectories: {status["completed_a"]}/21; B: {status["completed_b"]}/24; C: {status["completed_c"]}/144.  \n'
       f'{status["eta_caveat"]}\n\n'+(f'Error: {status["error"]}\n' if status['error'] else ''))
    md('design', '## What each stage establishes\n\n'
       '**A — Actual compute frontier.** Rerun continuous Late4, Late8 and Full on the original walk (three seeds) with deterministic kernels. '
       'Add full-model updates paced against the measured per-seed Late4/Late8 training-time budget. '
       'Off minibatches skip the heads too. Timing changes the spacing, never the LR or data choice. '
       'Report achieved update fractions and runtime mismatch; do not infer savings from update counts. '
       'Aggressive→periodic and aggressive→freeze switch at minibatch212, fixed from prior unlabeled development. '
       'A preflight found small CUDA nondeterministic update differences despite identical loss and RNG. '
       'Deterministic kernels eliminate them in a full-state roundtrip check. Earlier continuous runs are context only; '
       'new comparisons use the same numerical setting across all arms.\n\n'
       '**B — Repeated shifts.** Pixel-statistic PCA groups A/B/C/D; stream A–B–A–C–B–D–A, 96 minibatches/group. '
       'Every return uses distinct images. Regime banks are held out by clip prefix and used only for evaluation. '
       'The inherited BDD cohort and its original reservations remain; the new group assignment does not use attribute labels.\n\n'
       '**C — Is there adaptive value?** Twelve predeclared Late8 states (four stages × three seeds), '
       'four layer actions, three fresh paired augmentation draws:144 branches. '
       'Readouts at0/8/16/32, no appended continuation. '
       'Heads adapt for Late4/Late8/Full; Complete Skip freezes everything. '
       'Early stem+blocks1–4, middle blocks5–8, late blocks9–12+final norm. '
       'Same optimizer groups and0.75 layer decay for every enabled parameter.\n\n'
       '**Setting-validity gates:** A requires ≤5% measured cost mismatch on each seed; B requires a frozen-feature '
       'between-regime MMD above its within-regime split null, and a noncollapsed Late8 source. '
       'Passing these gates does not establish adaptive advantage. The independent-draw oracle is the test of that claim.\n\n'
       '**Outcomes:** LiDAR, continuous retrieval margin, historical neighborhoods, centered and uncentered rank, '
       'normalized dispersion and layer-wise CKA. Larger LiDAR/rank is not automatically better semantic utility. '
       'Time averages use trapezoidal integration on the registered readout grid, not endpoint-only scores. '
       'Training/decode, monitoring, external probes and wall time are reported separately.\n\n'
       '**External diagnostics:** scene, weather, lighting, traffic-light and pedestrian balanced accuracy '
       '(fixed linear and kNN protocol). At states104 and200, all actions/draws receive terminal probes '
       '(72 outcomes). Labels never enter features, thresholds, schedule selection or deployed actions. '
       'A semantic oracle is an offline diagnostic only.\n\n'
       '**Oracle analysis:** choose an action on two draws, evaluate on the third; compare with Skip, fixed Full '
       'and the best fixed action selected on the other two seeds. Report selection frequencies, action gaps, '
       'draw agreement and seed-level paired differences. Three seeds give limited precision. '
       'No predictor is fitted automatically.\n\n'
       '**Features saved for a later ridge study:** per-layer rank, retrieval, CKA, novelty, RBF MMD², '
       'gradient norms, actual AdamW trial-update magnitude, history and incoming redundancy. '
       'Reference samples for these features are past observations or the pre-existing monitor bank, '
       'never a future regime bank.\n\n'
       '**Resuming:** one rolling full model/optimizer/AMP checkpoint. Finished arms and branches are immutable JSON. '
       'No branch-model archive. New results are development evidence; reserved confirmation seeds remain untouched.\n')
    for phase, arms in (('a', A_ARMS), ('b', B_ARMS)):
        records = [a.read(p) for p in sorted((OUT/phase).glob('result-*.json'))] if (OUT/phase).exists() else []
        if phase == 'a' and not records:
            for seed in SEEDS:
                for old_arm, label in (('late', 'late4'), ('middle-late', 'late8'), ('full', 'full')):
                    p = OLD/f'result-{seed}-{old_arm}.json'
                    if p.exists():
                        r = a.read(p); r['arm'] = label+' (prior context; non-deterministic)'; records.append(r)
        if records:
            text = f'## Phase {phase.upper()} — completed trajectories\n\n'
            text += a.markdown_table(('Seed','Policy','Encoder updates','Train+decode min','Health min','External min','Wall min','Mean LiDAR','Mean margin','Cost error'),
                    [(r['seed'],r['arm'],r.get('encoder_updates','—'),f'{r["training_data_seconds"]/60:.2f}',
                      f'{r.get("health_seconds",0)/60:.2f}',f'{r.get("external_seconds",0)/60:.2f}',f'{r["wall_seconds"]/60:.2f}',
                      f'{r["mean"]["lidar"]:.3f}',f'{r["mean"]["margin"]:.5f}',
                      f'{r["cost_error"]:.1%}' if 'cost_error' in r else '—') for r in records])
            md('results-'+phase, text)
    for name in ('paired-reproduction', 'gate-a', 'gate-b', 'oracle-summary'):
        p = OUT/(name+'.json')
        if p.exists():
            import json
            value=a.read(p)
            if name=='oracle-summary' and 'metrics' in value:
                text='## Independent-draw diagnostic oracles\n\n'
                text+=a.markdown_table(('Selection target','States','Winner agreement','Mean action range','Gain vs Skip','Gain vs Full','Gain vs cross-seed fixed','Seed bootstrap95'),
                    [(key,r['states'],f'{r["draw_winner_agreement"]:.1%}',f'{r["mean_true_action_range"]:.5f}',
                      f'{r["independent_oracle_gain_vs_skip"]:+.5f}',f'{r["independent_oracle_gain_vs_full"]:+.5f}',
                      f'{r["independent_oracle_gain_vs_cross_seed_fixed"]:+.5f}',str(r['descriptive_seed_bootstrap95']))
                     for key,r in value['metrics'].items()])
                text+='\n\n'+value['interpretation']+' Full fold-level results: '+str(p)+'\n'
                md(name,text)
            else:
                md(name, '## '+name.replace('-',' ').title()+'\n\n```json\n'+json.dumps(value, indent=2)+'\n```\n')
    for filename in ('frontier-a.png', 'trajectory-b.png', 'oracles.png'):
        path = OUT/filename
        if path.exists():
            cells.append(dict(cell_type='code', id=filename.replace('.','-'), metadata={}, execution_count=None,
                              source=[f'from IPython.display import Image, display\ndisplay(Image(filename={str(path)!r}))'],
                              outputs=[dict(output_type='display_data', metadata={},
                                            data={'image/png':base64.b64encode(path.read_bytes()).decode()})]))
    doc = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')),
               nbformat=4, nbformat_minor=5)
    a.atomic(NOTEBOOK, doc); a.atomic(OUT/'progress.ipynb', doc)


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    records = [a.read(p) for p in (OUT/'a').glob('result-*.json')]
    # Do not pool legacy nondeterministic trajectories with new controlled arms.
    if not records:
        for seed in SEEDS:
            for arm, label in (('late','late4'),('middle-late','late8'),('full','full')):
                p = OLD/f'result-{seed}-{arm}.json'
                if p.exists():
                    r = a.read(p); r['arm'] = label+' (prior context)'; records.append(r)
    fig, axes = plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
    for arm in sorted({r['arm'] for r in records}):
        part = [r for r in records if r['arm']==arm]
        x = np.mean([r['training_data_seconds']/60 for r in part])
        for ax,key in zip(axes,('lidar','margin','neighbors')):
            y = np.mean([r['mean'][key] for r in part]); ax.scatter(x,y); ax.annotate(arm,(x,y),fontsize=6)
            ax.set(xlabel='Training + decode minutes',ylabel='Time-averaged '+key); ax.grid(alpha=.2)
    fig.suptitle('Compute–geometry frontier; completed development seeds only')
    fig.savefig(OUT/'frontier-a.png',dpi=140); plt.close(fig)
    records = [a.read(p) for p in (OUT/'b').glob('result-*.json')]
    if records:
        fig,axes = plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
        for arm in B_ARMS:
            part = [r for r in records if r['arm']==arm]
            if not part: continue
            for ax,key in zip(axes.flat,('current_margin','historical_margin','historical_neighbors','centered_rank')):
                x = [r['cursor'] for r in part[0]['rows']]
                y = np.mean([[r['banks']['audit'][key] if key=='centered_rank' else
                              (r.get(key) if r.get(key) is not None else np.nan) for r in p['rows']] for p in part],axis=0)
                ax.plot(x,y,label=arm); ax.set(xlabel='Minibatches',ylabel=key); ax.grid(alpha=.2)
                for boundary in range(BLOCK,672,BLOCK): ax.axvline(boundary,color='gray',lw=.5)
        axes[1,1].legend(fontsize=6)
        fig.suptitle('Repeated visual shifts: adaptation, retention and geometry (completed runs only)')
        fig.savefig(OUT/'trajectory-b.png',dpi=140);plt.close(fig)
