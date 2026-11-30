"""E202 fresh-seed schedules, health calibration, and paired SimSiam LR interventions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import product
import msvcrt
import os
from time import perf_counter

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn.functional import cosine_similarity, normalize

import run_e202_phase_a as a


OUT = a.OUT / 'phase-bc'
NOTEBOOK = a.NOTEBOOK.with_name('202b_o3_simsiam_schedule_branches.ipynb')
DEV = (1, 2, 3)
FRESH = (4, 5, 6)
LOW, HIGH = 3e-5, 9e-5
READS = (100, 212, 423, 846, 1269)
CASES = ((1, 100), (2, 846), (3, 1269))
ARMS = ('conservative', 'aggressive', 'periodic-conservative', 'aggressive-to-conservative',
        'aggressive-to-periodic', 'periodic-aggressive')
BRANCH_ACTIONS = {'skip': 0., 'conservative': LOW, 'aggressive': HIGH}
FOLLOW = (0, 1, 8, 16, 32)
FIELDS = ('rank', 'margin', 'centered_rank', 'dispersion', 'projector_rank', 'alignment', 'neighbors')
TARGETS = ('rank', 'margin', *(f'block_{i:02}' for i in range(1, 13)), 'output')


def publish(stage, progress, total, *, state='running', error=None, smoke=False):
    status = dict(state=state, stage=stage, cursor=progress, total=total, error=error,
                  pid=os.getpid(), updated=datetime.now().astimezone().isoformat())
    a.atomic(OUT / 'status.json', status)
    print(f'{state} · {stage} · {progress}/{total}', flush=True)
    if not smoke:
        notebook(status)


def notebook(status):
    design = a.read(OUT / 'design.json') if (OUT / 'design.json').exists() else {}
    schedule = [a.read(p) for p in sorted(OUT.glob('schedule-summary-*.json'))]
    counterfactual = [a.read(p) for p in sorted(OUT.glob('identification-*.json'))]
    text = f'''# E202 · LR schedules, calibration, and paired interventions

**{status['state'].capitalize()}** · {status['stage']} · {status['cursor']}/{status['total']}

Updated {status['updated']}. The worker saves this notebook and detailed JSON readouts as it progresses.

## Fresh-seed fixed schedules

The switch is fixed at minibatch **{design.get('switch', 'pending')}**, selected by the peak mean retrieval margin on the Phase A aggressive trajectories. The six trained arms and two freeze-at-checkpoint references use seeds 4–6. The external validation split matches Phase A. Training seconds include decoding and optimizer updates. Audit seconds are recorded separately in the schedule JSON. Time averages use arrival-weighted trapezoids between readouts.

## Health calibration and counterfactuals

Two fixed label-free 128-image panels are disjoint from the Phase A validation probe bank. Periodic conservative development trajectories set lower rank and margin bounds at the fifth percentile. Seed 3 checks the false-alarm frequency independently. The second panel audits transfer. These are operational bounds from reference trajectories, with downstream usefulness evaluated separately.

The identification pilot compares skip, 3e-5 and 9e-5 over 1 and 8 minibatches. It uses six full SimSiam states, paired conservative and aggressive at each of three stages. Each pair uses a different source seed, so stage and seed are confounded in this pilot. Three fresh augmentation draws share the same incoming stream and are paired within each state and duration. Common continuation is 32 conservative minibatches. One-minibatch effects trigger a 32-minibatch follow-up if fewer than three states show a rank or margin difference above both paired noise and the healthy eight-minibatch variation floor.

Ridge, constant action-specific effects, and recent-trend extrapolation predict aggressive-minus-conservative and skip-minus-conservative differences under held-out source seeds. Backbone rank, retrieval margin and each layer's CKA drift have separate targets. The primary predictor readout uses time-weighted continuation effects for aggressive minus conservative on the independent audit bank. Protective control is a proposed next deployment, maximizing permitted LR under rank, margin and compute constraints.

'''
    if status['error']:
        text += f'**Worker error** · `{status["error"]}`\n\n'
    if schedule:
        text += '## Completed schedule trajectories\n\n'
        text += a.markdown_table(('Policy', 'Seed', 'Updates', 'Train min', 'Mean scene linear', 'Final scene linear',
                                 'Final scene kNN', 'Final margin', 'Final rank', 'Final neighbor preservation'),
                                [(row['arm'], row['seed'], row['end']['updates'], f'{row["end"]["seconds"]/60:.1f}',
                                  f'{row["mean"]["scene linear"]:.2%}', f'{row["end"]["scores"]["scene linear"]:.2%}',
                                  f'{row["end"]["scores"]["scene kNN"]:.2%}', f'{row["end"]["health"]["margin"]:.4f}',
                                  f'{row["end"]["health"]["backbone_rank"]:.2f}',
                                  f'{row["end"]["health"]["neighborhood"]:.3f}') for row in schedule]) + '\n\n'
        periodic = {r['seed']: r for r in schedule if r['arm'] == 'periodic-conservative'}
        comparison = []
        for arm in sorted({row['arm'] for row in schedule} - {'periodic-conservative'}):
            pairs = [(r, periodic[r['seed']]) for r in schedule if r['arm'] == arm and r['seed'] in periodic]
            if pairs:
                effects = np.asarray([[100 * (r['mean']['scene linear'] - p['mean']['scene linear']),
                                       100 * (r['end']['scores']['scene kNN'] - p['end']['scores']['scene kNN']),
                                       r['mean']['margin'] - p['mean']['margin'],
                                       r['end']['seconds'] / p['end']['seconds']]
                                      for r, p in pairs]).mean(0)
                comparison.append((arm, len(pairs), f'{effects[0]:+.2f}', f'{effects[1]:+.2f}',
                                   f'{effects[2]:+.5f}', f'{effects[3]:.2f}×'))
        if comparison:
            text += '## Paired differences versus periodic conservative\n\n' + a.markdown_table(
                ('Policy', 'Seed pairs', 'Mean scene linear (pp)', 'Final scene kNN (pp)', 'Mean margin', 'Training time'),
                comparison) + '\n\n'
    if (OUT / 'calibration.json').exists():
        bounds = a.read(OUT / 'calibration.json')
        text += '## Calibrated safety bounds\n\n' + a.markdown_table(
            ('Bank', 'Rank minimum', 'Margin minimum', 'Healthy seed 3 joint violation rate'),
            [(bank, f'{value["rank"]:.3f}', f'{value["margin"]:.5f}', f'{value["holdout_violation"]:.1%}')
             for bank, value in bounds.items()]) + '\n\n'
    for result in counterfactual:
        duration = result['duration']
        text += f'## Aggressive minus conservative · {duration} minibatches\n\n'
        text += a.markdown_table(('Seed', 'Origin', 'Minibatch', 'Rank difference', 'Rank paired SD',
                                 'Margin difference', 'Margin paired SD', 'Final-layer CKA drift difference'),
                                [(row['seed'], row['origin'], row['at'], f'{row["mean"][0]:+.4f}', f'{row["sd"][0]:.4f}',
                                  f'{row["mean"][1]:+.5f}', f'{row["sd"][1]:.5f}', f'{row["mean"][-1]:+.5f}')
                                 for row in result['aggressive_differences']]) + '\n\n'
        text += a.markdown_table(('Held-out predictor', 'Rank RMSE', 'Margin RMSE', 'Final-layer CKA drift RMSE'),
                                 [(name, f'{scores["rank"]:.5g}', f'{scores["margin"]:.5g}', f'{scores["output"]:.5g}')
                                  for name, scores in result['rmse'].items()]) + '\n\n'
        text += a.markdown_table(('Bank', 'Skip violations', 'Conservative violations', 'Aggressive violations'),
                                 [(bank, *(f'{rates[action]:.1%}' for action in BRANCH_ACTIONS))
                                  for bank, rates in result['violation'].items()]) + '\n\n'
    page = dict(nbformat=4, nbformat_minor=5, metadata={}, cells=[
        dict(cell_type='markdown', id='progress', metadata={}, source=text.splitlines(keepends=True))])
    a.atomic(OUT / 'progress.ipynb', page)
    a.atomic(NOTEBOOK, page)


def stop():
    a.check_stop()
    if (OUT / 'stop-request.json').exists():
        raise a.StopRequested()


def switch_point(phase_a):
    positions = sorted({r['cursor'] for r in phase_a if r['arm'] == 'aggressive'})
    margins = {at: float(np.mean([r['health']['margin'] for r in phase_a
                                  if r['arm'] == 'aggressive' and r['cursor'] == at and r['seed'] in DEV]))
               for at in positions}
    return max(positions, key=margins.get), margins


def fresh_learner(seed, rate=LOW):
    torch.manual_seed(seed)
    model = a.learner()
    heads = torch.load(a.OUT / 'phase-a-settled-heads.pt', weights_only=True, map_location='cpu')
    missing, unexpected = model.load_state_dict(heads, strict=False)
    if unexpected or any(not item.startswith('encoder.') for item in missing):
        raise ValueError('Settled heads do not match the Phase A learner')
    groups = a.optim_groups.param_groups(model, rate, .05, layer_decay=.75, no_decay=True)
    for group in groups:
        group['lr_scale'] = group['lr'] / rate
    optimizer = torch.optim.AdamW(groups, lr=rate, weight_decay=.05, fused=True)
    return model, optimizer, torch.amp.GradScaler(a.DEVICE, init_scale=128.)


def update(model, optimizer, scaler, x, lr, rng):
    for group in optimizer.param_groups:
        group['lr'] = lr * group['lr_scale']
    return a.train(model, optimizer, scaler, x, rng)


def rate_for(arm, step, switch):
    """Apply periodic updates from a fixed, shared global arrival clock."""
    if arm == 'conservative':
        return LOW
    if arm == 'aggressive':
        return HIGH
    if arm == 'periodic-aggressive':
        return HIGH if step % 4 == 0 else 0.
    if arm in ('aggressive-to-conservative', 'aggressive-to-periodic') and step < switch:
        return HIGH
    return LOW if arm == 'aggressive-to-conservative' or step % 4 == 0 else 0.


def aggregate_schedule(arm, seed, rows):
    times = np.asarray([r['frames'] for r in rows])
    scores = {name: float(np.trapezoid([r['scores'][name] for r in rows], times) / times[-1])
              for name in rows[0]['scores']}
    health = {key: float(np.trapezoid([r['health'][key] for r in rows], times) / times[-1])
              for key in ('margin', 'backbone_rank', 'neighborhood')}
    a.atomic(OUT / f'schedule-summary-{arm}-{seed}.json',
             dict(arm=arm, seed=seed, mean={**scores, **health}, end=rows[-1], trajectory=rows))


def fixed_drive(index, seed, arm, switch, readouts, measure, file, end, *, smoke=False):
    path = OUT / file
    if path.exists():
        return a.read(path)
    active = OUT / f'{path.stem}-active.pt'
    model, optimizer, scaler = fresh_learner(seed)
    state = dict(cursor=0, updates=0, seconds=0., audit_seconds=0., frames=0, rows=[])
    if active.exists():
        state = a.restore(active, model, optimizer, scaler)
    if not state['rows'] and 0 in readouts:
        state['rows'].append(dict(cursor=0, frames=0, updates=0, seconds=0., **measure(model)))
    publish(path.stem, state['cursor'], end, smoke=smoke)
    for batch in index.stream(seed):
        if batch.step < state['cursor']:
            continue
        if batch.step >= end:
            break
        stop()
        rate = rate_for(arm, batch.step, switch)
        if rate and len(batch.images) > 1:
            tick = perf_counter()
            update(model, optimizer, scaler, index.decode(batch.images).to(a.DEVICE), rate, seed * 100_000 + batch.step)
            state['seconds'] += perf_counter() - tick
            state['updates'] += 1
        cursor = batch.step + 1
        state.update(cursor=cursor, frames=state['frames'] + len(batch.images))
        if cursor in readouts:
            tick = perf_counter()
            result = measure(model)
            state['audit_seconds'] += perf_counter() - tick
            state['rows'].append({**{key: value for key, value in state.items() if key != 'rows'}, **result})
        if cursor != end and (cursor % 100 == 0 or cursor in readouts):
            a.save_rolling(active, {**state, **a.pack(model, optimizer, scaler)})
        if cursor % 25 == 0 or cursor in readouts:
            publish(path.stem, cursor, end, smoke=smoke)
    if state['cursor'] != end:
        raise ValueError(f'Drive ended at {state["cursor"]} rather than {end}')
    a.atomic(path, state['rows'])
    active.unlink(missing_ok=True)
    return state['rows']


def frozen_tail(rows, at):
    frozen = next(row for row in rows if row['cursor'] == at)
    return [row if row['cursor'] <= at else {**frozen, 'cursor': row['cursor'], 'frames': row['frames']}
            for row in rows]


class Panel:
    def __init__(self, images, seed):
        self.images = images
        transform = a.v2.Compose([a.v2.RandomResizedCrop(224, scale=(.85, 1.), antialias=True),
                                  a.v2.RandomHorizontalFlip(), a.v2.ColorJitter(.10, .10)])
        with torch.random.fork_rng(devices=[]):
            self.views = []
            for offset in (0, 1):
                torch.manual_seed(seed + offset)
                self.views.append(torch.stack([transform(image) for image in images]))
        self.reference = None

    @torch.no_grad()
    def measure(self, model):
        model.eval()
        layers = [[] for _ in model.encoder.blocks]
        plain = a.encode(model, self.images, layers)
        stack = [torch.cat(parts) for parts in layers] + [plain]
        if self.reference is None:
            self.reference = stack
        z1, z2 = [a.encode(model, view) for view in self.views]
        p1, p2, p = [model.projector(z.to(a.DEVICE)) for z in (z1, z2, plain)]
        alignment = (cosine_similarity(model.predictor(p1), p2).mean() +
                     cosine_similarity(model.predictor(p2), p1).mean()) * .5
        unit = normalize(plain)
        diagonal = torch.eye(len(unit), dtype=torch.bool)
        logits = normalize(z1) @ normalize(z2).T
        negatives = logits.masked_fill(diagonal, -torch.inf)
        margin = logits.diagonal() - torch.maximum(negatives.amax(0), negatives.amax(1))

        def neighbors(x):
            y = normalize(x)
            return (y @ y.T).masked_fill(diagonal, -torch.inf).topk(10).indices

        overlap = (neighbors(plain)[:, :, None] == neighbors(self.reference[-1])[:, None, :]).any(dim=2)
        return dict(rank=a.measurements.rankme(plain), centered_rank=a.measurements.rankme(plain - plain.mean(0)),
                    projector_rank=a.measurements.rankme(p.cpu()), dispersion=float(unit.var(0, unbiased=False).sum()),
                    margin=float(margin.mean()), alignment=float(alignment), neighbors=float(overlap.float().mean()),
                    **{key: max(0., 1. - a.measurements.linear_cka(ref, current))
                       for key, ref, current in zip(TARGETS[2:], self.reference, stack, strict=True)})


def health_panels(pool, model):
    val = a.DATA / 'images' / '100k' / 'val'
    external = a.read(a.OUT / 'phase-a-validation-split.json')
    excluded = {name.split('-')[0] for name in external['fit'] + external['test']}
    candidates = sorted(val.glob('*.jpg'))
    rng = np.random.default_rng(202551)
    selected = []
    for i in rng.permutation(len(candidates)):
        path = candidates[i]
        prefix = path.stem.split('-')[0]
        if prefix not in excluded:
            selected.append(path)
            excluded.add(prefix)
        if len(selected) == 256:
            break
    a.atomic(OUT / 'health-panels.json', {name: [path.name for path in selected[i:i+128]]
                                        for name, i in (('monitor', 0), ('audit', 128))})
    panels = {name: Panel(a.decode(pool, selected[i:i+128]), seed)
              for name, i, seed in (('monitor', 0, 202552), ('audit', 128, 202562))}
    initial = {name: panel.measure(model) for name, panel in panels.items()}
    return panels, initial


def calibrate(index, panels, end, *, smoke):
    def measure(model):
        return {name: panel.measure(model) for name, panel in panels.items()}

    starts = (0,) if smoke else tuple(range(0, end - 7, 96))
    cursors = {end, *starts, *(start + 8 for start in starts)}
    trajectories = {seed: fixed_drive(index, seed, 'periodic-conservative', 0, cursors, measure,
                                     f'calibration-healthy-{seed}.json', end, smoke=smoke) for seed in DEV}
    observations = {seed: {row['cursor']: row for row in rows} for seed, rows in trajectories.items()}
    bounds = {}
    for name in panels:
        healthy = [row[name] for seed in DEV[:2] for row in trajectories[seed]]
        paired_changes = np.asarray([[observations[seed][at+8][name][key] - observations[seed][at][name][key]
                                      for key in ('rank', 'margin')] for seed in DEV[:2] for at in starts])
        lower_rank, lower_margin = np.quantile([[r['rank'], r['margin']] for r in healthy], .05, axis=0)
        bounds[name] = dict(rank=float(lower_rank), margin=float(lower_margin),
                            typical_eight=np.quantile(abs(paired_changes), .9, axis=0).tolist(),
                            holdout_violation=float(np.mean([row[name]['rank'] < lower_rank or row[name]['margin'] < lower_margin
                                                             for row in trajectories[DEV[-1]]])))
    a.atomic(OUT / 'calibration.json', bounds)
    return bounds


def to_cpu(item):
    if isinstance(item, torch.Tensor):
        return item.detach().to('cpu', copy=True)
    if isinstance(item, dict):
        return {k: to_cpu(v) for k, v in item.items()}
    if isinstance(item, list):
        return [to_cpu(v) for v in item]
    return item


def origin_state(index, seed, at, origin, panels, *, smoke=False):
    rate = BRANCH_ACTIONS[origin]
    model, optimizer, scaler = fresh_learner(seed, rate)
    batches = list(index.stream(seed))
    start = 0
    checkpoint = a.OUT / f'phase-a-branch-{origin}-{seed}-0423.pt'
    if at - 8 >= 423 and checkpoint.exists():
        start = a.restore(checkpoint, model, optimizer, scaler)['cursor']
        for group in optimizer.param_groups:
            group['lr_scale'] = group['lr'] / rate
    label = f'Rebuilding {origin} seed {seed} at {at}'
    publish(label, start, at, smoke=smoke)
    before = {}
    update_sizes = []
    for step in range(start, at):
        stop()
        if step == at - 8:
            before = {name: panel.measure(model) for name, panel in panels.items()}
        batch = batches[step]
        if len(batch.images) < 2:
            continue
        # Sample actual parameter changes over the last three available updates.
        params = list(model.encoder.parameters()) if step >= at - 3 else []
        old = [p.detach().clone() for p in params]
        update(model, optimizer, scaler, index.decode(batch.images).to(a.DEVICE), rate, seed * 100_000 + step)
        if params:
            with torch.no_grad():
                numerator = torch.stack([(p - q).norm().square() for p, q in zip(params, old, strict=True)]).sum()
                denominator = torch.stack([q.norm().square() for q in old]).sum()
                update_sizes.append(float((numerator / denominator).sqrt()))
        if (step + 1) % 100 == 0:
            publish(label, step + 1, at, smoke=smoke)
    current = {name: panel.measure(model) for name, panel in panels.items()}
    incoming = normalize(a.encode(model, index.decode(batches[at].images)))
    prior = normalize(a.encode(model, index.decode(batches[at-1].images)))
    novelty = 1. - float((incoming @ prior.T).amax(1).mean())
    redundancy = float(((incoming @ incoming.T).sum() - len(incoming)) / max(1, len(incoming)*(len(incoming)-1)))
    feature = ([current['monitor'][key] for key in FIELDS] +
               [current['monitor'][key] - before['monitor'][key] for key in FIELDS] +
               [novelty, redundancy, float(np.mean(update_sizes)) if update_sizes else 0.])
    return model, optimizer, scaler, to_cpu(a.pack(model, optimizer, scaler)), batches, before, current, feature


def branch_case(index, panels, seed, at, origin, durations, draws, *, smoke):
    readouts = (0, 1, 2) if smoke else FOLLOW
    combinations = [(duration, draw, action) for duration, draw, action in product(durations, draws, BRANCH_ACTIONS)]
    paths = {(duration, draw, action): OUT / f'branch-{seed}-{at}-{origin}-{duration}-{draw}-{action}.json'
             for duration, draw, action in combinations}
    pending = [key for key in combinations if not paths[key].exists()]
    if not pending:
        return [a.read(paths[key]) for key in combinations]
    model, optimizer, scaler, snapshot, batches, before, start, feature = origin_state(
        index, seed, at, origin, panels, smoke=smoke)
    loaded = [a.read(paths[key]) for key in combinations if paths[key].exists()]
    label = f'Paired branches · {origin} seed {seed} at {at}'
    # The draw fixes frames and augmentations across actions, including after skips.
    decoded = [index.decode(batch.images) for batch in batches[at:at+max(durations)+max(readouts)]]
    for duration, draw, action in pending:
        stop()
        model.load_state_dict(snapshot['model'])
        optimizer.load_state_dict(snapshot['optimizer'])
        scaler.load_state_dict(snapshot['scale'])
        points = []
        tick = perf_counter()
        for offset in range(duration + max(readouts)):
            stop()
            lr = BRANCH_ACTIONS[action] if offset < duration else LOW
            if lr and len(decoded[offset]) > 1:
                update(model, optimizer, scaler, decoded[offset].to(a.DEVICE), lr,
                       202_000_000 + seed * 100_000 + draw * 2000 + at + offset)
            follow = offset + 1 - duration
            if follow in readouts:
                points.append(dict(follow=follow, **{name: panel.measure(model) for name, panel in panels.items()}))
        row = dict(seed=seed, at=at, origin=origin, duration=duration, draw=draw, action=action,
                   features=feature, before=before, start=start, points=points, wall_seconds=perf_counter() - tick)
        a.atomic(paths[duration, draw, action], row)
        loaded.append(row)
        publish(label, len(loaded), len(combinations), smoke=smoke)
    return loaded


def analysis(rows, duration, bounds):
    grouped = {}
    for row in rows:
        if row['duration'] == duration:
            grouped.setdefault((row['seed'], row['at'], row['origin'], row['draw']), {})[row['action']] = row
    differences = []
    for (seed, at, origin, draw), action in sorted(grouped.items()):
        ref = action['conservative']
        for treatment in ('skip', 'aggressive'):
            row = action[treatment]
            delta = np.asarray([[target['audit'][key] - control['audit'][key] for key in TARGETS]
                                for target, control in zip(row['points'], ref['points'], strict=True)])
            follow = [point['follow'] for point in row['points']]
            slopes = np.asarray([row['start']['monitor'][key] - row['before']['monitor'][key]
                                 for key in TARGETS]) / 8
            sign = (BRANCH_ACTIONS[treatment] - LOW) / BRANCH_ACTIONS[origin]
            differences.append(dict(seed=seed, at=at, origin=origin, draw=draw, action=treatment,
                                    x=np.array([*row['features'], sign, *(np.asarray(row['features']) * sign)]),
                                    trend=duration * sign * slopes, trajectory=delta.tolist(),
                                    y=np.trapezoid(delta, follow, axis=0) / follow[-1]))
    summaries, samples = [], []
    for key in sorted({(row['seed'], row['at'], row['origin'], row['action']) for row in differences}):
        picks = [row for row in differences if (row['seed'], row['at'], row['origin'], row['action']) == key]
        truth = np.stack([row['y'] for row in picks])
        mean = truth.mean(0)
        sd = truth.std(0, ddof=1) if len(truth) > 1 else np.zeros_like(mean)
        direction = np.abs(np.sign(truth).mean(0)) == 1
        floor = np.asarray(bounds['audit']['typical_eight'])
        meaningful = (abs(mean[:2]) > np.maximum(sd[:2], floor)) & direction[:2]
        samples.append({**picks[0], 'y': mean, 'meaningful': meaningful})
        summaries.append(dict(seed=key[0], at=key[1], origin=key[2], action=key[-1],
                              mean=mean.tolist(), sd=sd.tolist(),
                              practical=bool(meaningful.any()),
                              horizon_means=np.mean([r['trajectory'] for r in picks], axis=0).tolist()))
    errors = {action: {name: [] for name in ('constant by action', 'recent trend', 'ridge')}
              for action in ('aggressive', 'skip')}
    predicted = []
    for seed in sorted({row['seed'] for row in samples}):
        fit = [r for r in samples if r['seed'] != seed]
        held = [r for r in samples if r['seed'] == seed]
        if not fit:
            continue
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.)).fit([r['x'] for r in fit], [r['y'] for r in fit])
        for row in held:
            constant = np.mean([item['y'] for item in fit if item['action'] == row['action']], axis=0)
            results = errors[row['action']]
            for name, prediction in zip(results, (constant, row['trend'], ridge.predict([row['x']])[0]), strict=True):
                results[name].append((prediction - row['y'])**2)
                predicted.append(dict(seed=row['seed'], at=row['at'], origin=row['origin'], action=row['action'],
                                      method=name, predicted=prediction.tolist(), observed=row['y'].tolist(),
                                      meaningful_rank_margin=row['meaningful'].tolist()))
    rmse = {action: {name: dict(zip(TARGETS, np.sqrt(np.mean(values, axis=0)).tolist(), strict=True))
                     for name, values in records.items() if values} for action, records in errors.items()}
    aggressive = [row for row in summaries if row['action'] == 'aggressive']
    violation = {bank: {action: float(np.mean([point[bank]['rank'] < limit['rank'] or point[bank]['margin'] < limit['margin']
                                              for row in rows if row['duration'] == duration and row['action'] == action
                                              for point in row['points']])) for action in BRANCH_ACTIONS}
                 for bank, limit in bounds.items()}
    result = dict(duration=duration, targets=TARGETS, aggressive_differences=aggressive,
                  skip_differences=[row for row in summaries if row['action'] == 'skip'],
                  rmse=rmse['aggressive'], skip_rmse=rmse['skip'], violation=violation, held_out=predicted,
                  practical_states=sum(row['practical'] for row in aggressive))
    a.atomic(OUT / f'identification-{duration:02}.json', result)
    return result


def main(smoke):
    stage_a = a.read(a.OUT / 'phase-a-summary.json')
    if stage_a['status']['state'] != 'complete':
        raise ValueError('Phase A fixed-policy trajectories are incomplete')
    switch, margins = switch_point(stage_a['results'])
    a.atomic(OUT / 'design.json', dict(switch=switch, dev_margins=margins, dev=DEV, fresh=FRESH, cases=CASES,
                                      arms=ARMS, paired_draws=[1, 2, 3], durations=[1, 8], continuation=32))
    publish('Preparing matched data', 0, 0, smoke=smoke)
    with ThreadPoolExecutor(max_workers=8) as pool:
        index = a.TrainIndex(pool)
        val = a.AuditBank(pool)
        frozen_model = fresh_learner(0)[0]
        baseline, anchor = a.audit(frozen_model, val, None)
        panels, initial = health_panels(pool, frozen_model)
        del frozen_model
        for seed in (FRESH[:1] if smoke else FRESH):
            end = 8 if smoke else len(index.stream(seed))
            turn_at = 4 if smoke else switch
            for arm in (('aggressive-to-periodic',) if smoke else ARMS):
                rows = fixed_drive(index, seed, arm, turn_at, {turn_at, *READS, end},
                                   lambda model: a.audit(model, val, anchor)[0], f'schedule-{arm}-{seed}.json', end,
                                   smoke=smoke)
                if not smoke:
                    rows = [dict(cursor=0, frames=0, updates=0, seconds=0., **baseline), *rows]
                    aggregate_schedule(arm, seed, rows)
                    if arm in ('conservative', 'aggressive'):
                        at = switch if arm == 'aggressive' else a.FREEZE_AT
                        aggregate_schedule(f'{arm}-to-freeze', seed, frozen_tail(rows, at))
                    publish(f'Completed {arm} · seed {seed}', end, end)
        del val
        end = 8 if smoke else len(index.stream(1))
        bounds = calibrate(index, panels, end, smoke=smoke)
        a.atomic(OUT / 'initial-health.json', initial)
        cases = ((1, 8), (2, 9)) if smoke else CASES
        draws = (1,) if smoke else (1, 2, 3)
        durations = (1,) if smoke else (1, 8)
        rows = [row for seed, at in cases for origin in ('conservative', 'aggressive')
                for row in branch_case(index, panels, seed, at, origin, durations, draws, smoke=smoke)]
        results = {duration: analysis(rows, duration, bounds) for duration in durations}
        if not smoke and results[1]['practical_states'] < 3:
            longer = [row for seed, at in cases for origin in ('conservative', 'aggressive')
                      for row in branch_case(index, panels, seed, at, origin, (32,), draws, smoke=smoke)]
            analysis(longer, 32, bounds)
    publish('Fixed schedules, calibration, and paired interventions saved', 1, 1, state='complete', smoke=smoke)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='Verify the branch loop on short trajectories in a separate directory')
    args = parser.parse_args()
    if args.smoke:
        OUT = OUT / 'smoke'
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    with (a.OUT / 'phase-a.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            main(args.smoke)
        except a.StopRequested:
            publish('Stopped at the last saved state', 0, 0, state='stopped', smoke=args.smoke)
        except Exception as error:
            publish('E202 Phase B/C worker stopped', 0, 0, state='failed', error=str(error), smoke=args.smoke)
            raise
