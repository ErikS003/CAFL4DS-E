"""Run the published P1.2.5 SimSiam recipe and matched E202 fixed policies on CUDA."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from errno import ENOSPC
from hashlib import file_digest
from itertools import islice
import json
import msvcrt
import os
from pathlib import Path
from shutil import disk_usage
import sys
from time import perf_counter, sleep

import numpy as np
from PIL import Image
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
import torch
from torchvision.transforms import v2
from torch.utils.checkpoint import checkpoint


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
OUT = Path(os.environ.get('CAFL_E_E202_DIR', ROOT / 'o3-simsiam-control'))
UPSTREAM_COMMIT = '504db9999c5c4dd0ae0c48efae430b38deaff3e4'
UPSTREAM = Path(os.environ.get('CAFL_E_UPSTREAM', OUT / 'upstream' / f'cafl4ds-{UPSTREAM_COMMIT}'))
PROJECT = WORKSPACE / 'project' / 'cafl4ds'
NOTEBOOK = OUT / '202_o3_simsiam_control.ipynb'
WEIGHTS = PROJECT / 'outputs' / 'checkpoints'
BACKBONE = Path(os.environ.get('CAFL_E_DINO_CHECKPOINT', WEIGHTS / 'dino_vitbase16_pretrain.pth'))
FULL_DINO = WEIGHTS / 'dino_vitbase16_pretrain_full_checkpoint.pth'
DATA = Path(os.environ.get('CAFL_E_BDD100K', WORKSPACE / 'datasets' / 'bdd100k'))
SOURCE = 'https://aidotse.github.io/cafl4ds/experiments/phase1/P1.2.5/'
SCENES = {'city street', 'highway', 'residential'}
SEEDS = (1, 2, 3)
READOUTS = (100, 212, 423, 846, 1269)
FREEZE_AT = 423
HEAD_LIMIT = 3000
BATCH = 32
DEVICE = 'cuda'

sys.path.insert(0, str(UPSTREAM))
from cafl4ds import measurements, optim_groups, warmup
from cafl4ds.data.attributes import AttributedImages, _index_scenes, _rank_regimes, _TIMEOFDAY_RANK
from cafl4ds.data.regime import RegimeStream
from cafl4ds.models.vit_mae_pretrained import MAEPretrainedViTEncoder
from cafl4ds.ssl.dino import build_dino
from cafl4ds.ssl.factory import build_simsiam


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def atomic(path, data):
    partial = path.with_suffix(path.suffix + '.tmp')
    with partial.open('w', encoding='utf-8', newline='\n') as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    replace(partial, path)


def replace(partial, target):
    for attempt in range(6):
        try:
            partial.replace(target)
            return
        except PermissionError:
            if attempt == 5:
                raise
            sleep(.05 * 2**attempt)


def save(path, obj):
    partial = path.with_suffix('.tmp')
    for attempt in range(3):
        try:
            with partial.open('wb') as handle:
                torch.save(obj, handle)
                handle.flush()
                os.fsync(handle.fileno())
            replace(partial, path)
            return
        except (OSError, RuntimeError) as error:
            partial.unlink(missing_ok=True)
            if ENOSPC in (getattr(error, 'errno', None), getattr(error.__context__, 'errno', None)):
                raise OSError(ENOSPC, 'No space left on device', str(path)) from error
            if not isinstance(error, OSError) and not any(
                message in str(error) for message in ('PytorchStreamWriter failed writing', 'unexpected pos')
            ):
                raise
            detail = f'{path.name}: {error} · {disk_usage(path.parent).free / 2**30:.2f} GiB free'
            if attempt == 2:
                raise OSError(detail) from error
            print(f'Retrying checkpoint write · {detail}', flush=True)
            sleep(.5 * (attempt + 1))


def save_rolling(path, state, *, required=False):
    """Preserve the last durable state and retry at the next save point if space is tight."""
    previous_bytes = path.stat().st_size if path.exists() else 0
    free = disk_usage(path.parent).free
    if required or not previous_bytes or free >= previous_bytes:
        try:
            save(path, state)
            return
        except OSError as error:
            if error.errno != ENOSPC or required or not previous_bytes:
                raise
            free = disk_usage(path.parent).free
    print(f'Postponing rolling checkpoint at minibatch {state["cursor"]} · '
          f'{free / 2**30:.2f} GiB free · previous checkpoint retained', flush=True)


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


class StopRequested(Exception):
    pass


def check_stop():
    if (OUT / 'stop-request.json').exists():
        raise StopRequested()


def load_train_record(path):
    row = read(path)
    attrs = row['attributes']
    scene, day, weather = (attrs.get(k) for k in ('scene', 'timeofday', 'weather'))
    if scene in SCENES and day in _TIMEOFDAY_RANK and weather not in (None, '', 'undefined'):
        return [path.stem + '.jpg', day, weather, scene]
    return None


class TrainIndex:
    """Feed file indices into the original reservation and regime-ordering code."""

    def __init__(self, pool):
        self.pool = pool
        cache = OUT / 'phase-a-train-index.json'
        if not cache.exists():
            present = {p.name for p in (DATA / 'images' / '100k' / 'train').glob('*.jpg')}
            labels = sorted((DATA / 'labels' / 'train').glob('*.json'))
            records = [r for r in pool.map(load_train_record, labels) if r and r[0] in present]
            atomic(cache, records)
        records = read(cache)
        self.paths = [DATA / 'images' / '100k' / 'train' / item[0] for item in records]
        regimes = [(item[1], item[2]) for item in records]
        scenes = [item[3] for item in records]
        order, ids, names = _rank_regimes(set(regimes))
        scene_ids, scene_names = _index_scenes(set(scenes))
        day_ids = {k: i for i, k in enumerate(sorted({r[0] for r in regimes}, key=_TIMEOFDAY_RANK.get))}
        # RegimeStream leaves floating inputs alone and uses them only for indexing.
        self.data = AttributedImages(torch.arange(len(records), dtype=torch.float32),
                                     torch.tensor([ids[r] for r in regimes]),
                                     torch.tensor([scene_ids[s] for s in scenes]), order, names, scene_names,
                                     stratum=torch.tensor([day_ids[r[0]] for r in regimes]),
                                     stratum_names={i: k for k, i in day_ids.items()})

    def load(self):
        return self.data

    def stream(self, seed):
        return RegimeStream(self, batch_size=BATCH, seed=seed, support_per_canary=100, query_per_canary=100,
                            stratify_canary=True, select_support_per_canary=450, select_query_per_canary=450,
                            well_fraction=.05)

    def decode(self, indices):
        return decode(self.pool, (self.paths[i] for i in indices.long().tolist()))


def image_tensor(path):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)).copy()
        return torch.from_numpy(pixels).permute(2, 0, 1)


def decode(pool, paths):
    return torch.stack(list(pool.map(image_tensor, paths))).float().div_(255.)


class AuditBank:
    """A fixed validation subset completely outside the training and settling pools."""

    def __init__(self, pool):
        records = read(DATA / 'labels' / 'det_20' / 'det_val.json')
        data = [(rec['name'], rec['attributes'], {obj['category'] for obj in rec.get('labels', [])})
                for rec in records if rec['attributes']['scene'] in SCENES]
        groups = np.array([a['scene'] for _, a, _ in data])
        _, chosen = train_test_split(np.arange(len(data)), test_size=1200, stratify=groups, random_state=202)
        fit, query = train_test_split(np.arange(len(chosen)), train_size=.4, stratify=groups[chosen], random_state=203)
        names, attrs, counts = zip(*(data[index] for index in chosen), strict=True)
        paths = [DATA / 'images' / '100k' / 'val' / name for name in names]
        # Retain raw bytes on the host; encode() converts only its current
        # eight-image batch. This preserves float32 pixel values while avoiding
        # a permanent 1200x3x224x224 float allocation (~689 MiB).
        self.images = torch.stack(list(pool.map(image_tensor, paths)))
        self.labels = {'scene': np.array([a['scene'] for a in attrs]),
                       'weather': np.array([a['weather'] for a in attrs]),
                       'lighting': np.array([a['timeofday'] for a in attrs]),
                       'traffic light': np.array(['traffic light' in s for s in counts]),
                       'pedestrian': np.array(['pedestrian' in s or 'person' in s for s in counts])}
        self.fit, self.query = fit, query
        self.classes = {task: [label for label in np.unique(y).tolist() if label != 'undefined'
                               and (y[fit] == label).sum() >= 5 and (y[query] == label).sum() >= 5]
                        for task, y in self.labels.items()}
        if any(len(labels) < 2 for labels in self.classes.values()):
            raise ValueError('A validation task has fewer than two supported classes')
        self.health = self.images[:128].float().div_(255.)
        self.augment = v2.Compose([v2.RandomResizedCrop(224, scale=(.85, 1.), antialias=True),
                                   v2.RandomHorizontalFlip(), v2.ColorJitter(.10, .10)])
        with torch.random.fork_rng(devices=[]):
            self.views = []
            for seed in (202301, 202302):
                torch.manual_seed(seed)
                self.views.append(torch.stack([self.augment(x) for x in self.health]))
        atomic(OUT / 'phase-a-validation-split.json', {'fit': [names[i] for i in fit], 'test': [names[i] for i in query],
                                                      'classes': self.classes})


def encoder():
    return MAEPretrainedViTEncoder(str(BACKBONE))


def inhibit_activation_storage(block):
    forward = block.forward

    def recompute(x, *args, **kwargs):
        if torch.is_grad_enabled() and block.training and block.norm1.weight.requires_grad:
            return checkpoint(forward, x, *args, use_reentrant=False, **kwargs)
        return forward(x, *args, **kwargs)

    block.forward = recompute


def learner(native=False):
    backbone = encoder()
    if native:
        model = build_dino(backbone, checkpoint=str(FULL_DINO), global_scale=(.25, 1.), local_scale=(.05, .25),
                           n_local=10, teacher_temp=.07)
        blocks = model.student.blocks
    else:
        model = build_simsiam(backbone)
        blocks = model.encoder.blocks
    for block in blocks:
        inhibit_activation_storage(block)
    return model.to(DEVICE)


def train(model, optimizer, scale, images, seed, native=False):
    model.train()
    if native:
        model.encoder.eval()
        model.teacher_head.eval()
    # A retry reuses the same augmented batch and restores normalization and center buffers.
    buffers = [(v, v.clone()) for v in model.buffers()]
    for _ in range(6):
        torch.manual_seed(seed)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE, dtype=torch.float16):
            loss = model.training_step(images)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite SSL loss')
        scale.scale(loss).backward()
        scale.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        scale.step(optimizer)
        old_scale = scale.get_scale()
        scale.update()
        if scale.get_scale() >= old_scale:
            if native:
                model.after_step()
            return float(loss.detach()), float(norm)
        for target, initial in buffers:
            target.copy_(initial)
    raise FloatingPointError('Repeated gradient overflow')


@torch.no_grad()
def encode(model, images, layers=None):
    """Collect patch-mean readouts using the same upstream encoder surface."""
    embedded = []
    handles = []
    if layers is not None:
        def capture(index):
            def hook(_layer, _args, tokens):
                layers[index].append(tokens[:, 1:].float().mean(dim=1).cpu())
            return hook
        handles = [block.register_forward_hook(capture(i)) for i, block in enumerate(model.encoder.blocks)]
    try:
        with torch.autocast(DEVICE, dtype=torch.float16):
            for batch in images.split(8):
                if batch.dtype == torch.uint8:
                    batch = batch.float().div_(255.)
                embedded.append(model.encoder.embed(batch).float().cpu())
    finally:
        for handle in handles:
            handle.remove()
    return torch.cat(embedded)


@torch.no_grad()
def audit(model, bank, anchor, native=False):
    model.eval()
    layers = [[] for _ in model.encoder.blocks]
    health = encode(model, bank.health, layers)
    features = torch.cat([health, encode(model, bank.images[len(health):])])
    stack = [torch.cat(parts) for parts in layers]
    if anchor is None:
        anchor = [health, stack]
    before, before_layers = anchor
    view_features = [encode(model, view) for view in bank.views]
    a, b = [torch.nn.functional.normalize(z, dim=1) for z in view_features]
    similarity = a @ b.T
    diagonal = torch.eye(len(a), dtype=torch.bool)
    margin = similarity.diagonal() - torch.maximum(similarity.masked_fill(diagonal, -torch.inf).amax(1),
                                                   similarity.masked_fill(diagonal, -torch.inf).amax(0))
    def neighbors(x):
        x = torch.nn.functional.normalize(x, dim=1)
        return (x @ x.T).masked_fill(diagonal, -torch.inf).topk(10).indices
    overlap = (neighbors(before)[:, :, None] == neighbors(health)[:, None, :]).any(dim=2).float().mean()
    if native:
        projected = torch.cat([model.embedding_surfaces(x)['proj'].cpu() for x in bank.health.split(8)])
        agreement = None
    else:
        projected = model.projector(health.to(DEVICE)).cpu()
        z1, z2 = [model.projector(z.to(DEVICE)) for z in view_features]
        agreement = float((torch.nn.functional.cosine_similarity(model.predictor(z1), z2).mean() +
                           torch.nn.functional.cosine_similarity(model.predictor(z2), z1).mean()) * .5)
    signal = dict(backbone_rank=measurements.rankme(health), projector_rank=measurements.rankme(projected),
                  centered_rank=measurements.rankme(health - health.mean(0)), margin=float(margin.mean()),
                  top1=float((margin > 0).float().mean()), neighborhood=float(overlap), agreement=agreement,
                  drift=[max(0., 1. - measurements.linear_cka(old, new))
                         for old, new in zip([*before_layers, before], [*stack, health], strict=True)])
    scores = {}
    for task, y in bank.labels.items():
        fit = bank.fit[np.isin(y[bank.fit], bank.classes[task])]
        query = bank.query[np.isin(y[bank.query], bank.classes[task])]
        support, testing = (features[fit], y[fit]), (features[query], y[query])
        for name, predict in [('linear', measurements.linear_predict), ('kNN', measurements.knn_predict)]:
            predictions, target = predict(lambda x: x, support, testing)
            scores[f'{task} {name}'] = float(balanced_accuracy_score(target, predictions))
    return {'health': signal, 'scores': scores}, anchor


def markdown_table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])


def publish(state, active, *, progress=0, total=0, error=None):
    rows = [read(path) for path in sorted(OUT.glob('phase-a-readout-*.json'))]
    status = dict(state=state, active=active, cursor=progress, total=total, error=error,
                  pid=os.getpid(), updated=datetime.now().astimezone().isoformat(), readouts=len(rows))
    atomic(OUT / 'phase-a-status.json', status)
    atomic(OUT / 'phase-a-summary.json', {'status': status, 'results': rows})
    text = f'''# E202 · SimSiam on DINO

**{state.capitalize()}** · {active} · {progress:,}/{total:,} minibatches

Updated {status['updated']}.
The worker rewrites this notebook at checkpoints. Reopen it to see the latest saved readout.

## Phase A · Reconstruct P1.2.5 and compare fixed policies

Recovered the official DINO ViT-B/16 initialization and the original training implementation from the [P1.2.5 report]({SOURCE}) and [source snapshot](https://github.com/aidotse/cafl4ds/tree/{UPSTREAM_COMMIT}). The backbone checkpoint SHA-256 matches the published config. Inputs are 224 px with batch size 32. The walk uses the three published BDD scenes, ordered by time of day and weather. The original stream code reserves the probe and selection sets and a disjoint 5% stationary settling pool.

The SimSiam heads settle at LR 3e-4 with the encoder frozen. The original loss-plateau rule uses a 200-step window, tolerance 0.002, and a 500-step minimum. Drive optimizers start fresh. Adaptive SimSiam rates are 3e-5 and 9e-5, with 0.75 layer-wise LR decay, exempt norm and bias parameters, position embeddings and tokens, AdamW weight decay 0.05, and gradient clipping at 1.0. CUDA mixed precision and activation recomputation accommodate the local GPU. Image reservations are rebuilt from the local metadata order. The fixed audit uses a seeded 1,200-image BDD-val subset, with balanced accuracy from frozen kNN and linear probes on classes with at least five examples in each split. Those labels are used solely for external evaluation.

The adapt-once baseline freezes the complete learner after 423 minibatches, with subsequent backbone readouts reused from that point. The periodic arm trains conservatively every fourth minibatch. Each arm reports arrivals and optimizer updates separately. The frozen, head-only, conservative, aggressive, early-freeze, periodic, and native DINO references share the same pretrained backbone. The archived ViT-S/16 checks remain in the reference summary.

## Predictive control

Controller A maximizes predicted learning under the stability and compute constraints. Controller B permits the highest learning rate under the same constraints. Both wait for useful adaptation, monitor calibration, and paired action effects on independent trajectories. Initial actions are skip, conservative, and aggressive over 1 and 8 minibatches, with a shared continuation. Twenty-four to forty-eight checkpoint states are needed for the expanded held-out predictor assessment.

'''
    if error:
        text += f'**Worker error** · `{error}`\n\n'
    if rows:
        text += '## Saved external and representation readouts\n\n'
        text += markdown_table(('Policy', 'Seed', 'Minibatch', 'Arrivals', 'Updates', 'Train minutes',
                                'Scene linear', 'Scene kNN', 'Weather linear', 'Traffic-light linear',
                                'Backbone rank', 'Projector rank', 'Retrieval margin'),
                               [(r['arm'], r['seed'], r['cursor'], r['frames'], r['updates'], f"{r['seconds']/60:.2f}",
                                 *(f"{r['scores'][target]:.2%}" for target in
                                   ('scene linear', 'scene kNN', 'weather linear', 'traffic light linear')),
                                 f"{r['health']['backbone_rank']:.2f}", f"{r['health']['projector_rank']:.2f}",
                                 f"{r['health']['margin']:.4f}") for r in rows]) + '\n'
    page = dict(nbformat=4, nbformat_minor=5, metadata={}, cells=[
        dict(cell_type='markdown', id='status', metadata={}, source=text.splitlines(keepends=True))])
    atomic(OUT / 'progress.ipynb', page)
    atomic(NOTEBOOK, page)
    print(f'{state} · {active} · {progress}/{total} · {len(rows)} readouts', flush=True)


def pack(model, optimizer, scale):
    return {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scale': scale.state_dict()}


def restore(path, model, optimizer, scale):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(state.pop('model'))
    optimizer.load_state_dict(state.pop('optimizer'))
    scale.load_state_dict(state.pop('scale'))
    return state


def settle(index):
    output = OUT / 'phase-a-settled-heads.pt'
    if output.exists():
        return output
    active = OUT / 'phase-a-settling-active.pt'
    stream = index.stream(0)
    torch.manual_seed(0)
    model = learner()
    model.encoder.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=.05, fused=True)
    scale = torch.amp.GradScaler(DEVICE, init_scale=128.)
    plateau = warmup.PlateauCriterion(window=200, tol=.002, min_steps=500)
    state = {'losses': [], 'seconds': 0.}
    initial = {n: p.detach().cpu().clone() for n, p in model.encoder.state_dict().items()}
    if active.exists():
        state = restore(active, model, optimizer, scale)
    losses = state['losses']
    start = len(losses)
    publish('running', 'Settling SimSiam heads with the DINO encoder frozen', progress=start, total=HEAD_LIMIT)
    for _ in range(100):
        settled = plateau.settled(losses)
        if settled or len(losses) >= HEAD_LIMIT:
            break
        for batch in stream.stationary_batches():
            if len(batch.images) < 2:
                continue
            start -= 1
            if start >= 0:
                continue
            check_stop()
            tick = perf_counter()
            value, _ = train(model, optimizer, scale, index.decode(batch.images).to(DEVICE), 10_000 + len(losses))
            losses.append(value)
            state['seconds'] += perf_counter() - tick
            if len(losses) == 1 or len(losses) % 25 == 0:
                save(active, {**state, **pack(model, optimizer, scale)})
                publish('running', 'Settling SimSiam heads with the DINO encoder frozen', progress=len(losses), total=HEAD_LIMIT)
            if len(losses) >= HEAD_LIMIT or plateau.settled(losses):
                break
    if not all(torch.equal(initial[n], p.cpu()) for n, p in model.encoder.state_dict().items()):
        raise ValueError('The encoder changed during frozen head settling')
    if not plateau.settled(losses):
        raise ValueError('Head-settling loss did not pass the published plateau rule')
    save(output, {k: v for k, v in model.state_dict().items() if not k.startswith('encoder.')})
    atomic(OUT / 'phase-a-settling.json', {**state, 'steps': len(losses), 'plateaued': True,
                                          'encoder_bit_identical': True, 'split': stream.split_fingerprint()})
    active.unlink(missing_ok=True)
    return output


def write_readout(arm, seed, cursor, state, result):
    row = {**result, 'arm': arm, 'seed': seed, 'cursor': cursor,
           **{k: state[k] for k in ('frames', 'updates', 'seconds')}}
    atomic(OUT / f'phase-a-readout-{arm}-{seed}-{cursor:04}.json', row)
    return row


def run_arm(arm, seed, index, bank, anchor, head_path, max_steps):
    stream = index.stream(seed)
    end = min(max_steps, len(stream)) if max_steps else len(stream)
    done = OUT / f'phase-a-readout-{arm}-{seed}-{end:04}.json'
    if done.exists():
        return
    native = arm == 'native-dino'
    if native and not FULL_DINO.exists():
        raise FileNotFoundError(FULL_DINO)
    active = OUT / f'phase-a-{arm}-{seed}-active.pt'
    branch = OUT / f'phase-a-branch-{arm}-{seed}-{FREEZE_AT:04}.pt'
    torch.manual_seed(seed)
    model = learner(native)
    if not native:
        mismatched = model.load_state_dict(torch.load(head_path, map_location='cpu', weights_only=True), strict=False)
        if mismatched.unexpected_keys or any(not k.startswith('encoder.') for k in mismatched.missing_keys):
            raise ValueError('Settled SimSiam heads do not match the drive model')
    if arm == 'head-only':
        model.encoder.requires_grad_(False)
    lr = 9e-5 if arm in ('aggressive', 'native-dino') else 3e-5
    groups = optim_groups.param_groups(model, lr, .05, layer_decay=.75, no_decay=True)
    optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=.05, fused=True)
    scale = torch.amp.GradScaler(DEVICE, init_scale=128.)
    state = dict(cursor=0, frames=0, updates=0, seconds=0., last_loss=None, grad_norm=None)
    checkpoints = [path for path in (active, branch) if path.exists()]
    if checkpoints:
        latest = max(checkpoints, key=lambda path: path.stat().st_mtime_ns)
        state = restore(latest, model, optimizer, scale)
        if state['cursor'] == FREEZE_AT and arm in ('conservative', 'aggressive') and not branch.exists():
            os.link(latest, branch)
        print(f'Restored {latest.name} at minibatch {state["cursor"]}', flush=True)
    if native:
        model.set_horizon(len(stream))
        model._step = state['updates']
        if state['cursor'] == 0:
            publish('running', f'Priming the native DINO teacher center · seed {seed}', total=end)
            with torch.random.fork_rng(devices=[0]), torch.autocast(DEVICE, dtype=torch.float16):
                torch.manual_seed(20230)
                frames = torch.tensor(stream._well_indices)
                model.prime(index.decode(x).to(DEVICE) for x in frames.split(8))
    readouts = {*READOUTS, end}
    publish('running', f'{arm} · seed {seed}', progress=state['cursor'], total=end)
    for batch in islice(iter(stream), state['cursor'], end):
        check_stop()
        cursor = batch.step + 1
        if len(batch.images) > 1 and (arm != 'periodic' or batch.step % 4 == 0):
            tick = perf_counter()
            value, norm = train(model, optimizer, scale, index.decode(batch.images).to(DEVICE),
                                seed * 100_000 + batch.step, native)
            state.update(last_loss=value, grad_norm=norm, updates=state['updates'] + 1,
                         seconds=state['seconds'] + perf_counter() - tick)
        state.update(cursor=cursor, frames=state['frames'] + len(batch.images))
        if cursor == 1 or cursor % 10 == 0:
            publish('running', f'{arm} · seed {seed}', progress=cursor, total=end)
        if cursor % 50 == 0 and cursor not in readouts:
            save_rolling(active, {**state, **pack(model, optimizer, scale)})
        if cursor in readouts:
            result, _ = audit(model, bank, anchor, native)
            # Commit the readout before moving the durable cursor past it.
            write_readout(arm, seed, cursor, state, result)
            keep_branch = cursor == FREEZE_AT and arm in ('conservative', 'aggressive')
            if cursor != end or keep_branch:
                save_rolling(active, {**state, **pack(model, optimizer, scale)}, required=keep_branch)
            if keep_branch and not branch.exists():
                # Replacing the rolling checkpoint later leaves this link to its old contents intact.
                os.link(active, branch)
            if cursor == end:
                active.unlink(missing_ok=True)
            publish('running', f'{arm} · seed {seed}', progress=cursor, total=end)


def freeze_reference(seed, index, max_steps):
    stream = index.stream(seed)
    end = min(max_steps, len(stream)) if max_steps else len(stream)
    base = None
    frames = 0
    for batch in islice(iter(stream), end):
        cursor = batch.step + 1
        frames += len(batch.images)
        if cursor in {*READOUTS, end}:
            if cursor <= FREEZE_AT:
                base = read(OUT / f'phase-a-readout-conservative-{seed}-{cursor:04}.json')
            write_readout('adapt-once-freeze', seed, cursor, {**base, 'frames': frames}, base)


def main(max_steps):
    if digest(BACKBONE) != 'bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e':
        raise ValueError('The pretrained ViT-B/16 checkpoint hash did not match P1.2.5')
    publish('running', 'Preparing the published BDD100K regime walk')
    with ThreadPoolExecutor(max_workers=8) as pool:
        index = TrainIndex(pool)
        walk = index.stream(SEEDS[0])
        atomic(OUT / 'phase-a-design.json', dict(upstream=UPSTREAM_COMMIT, source=SOURCE, backbone_sha256=digest(BACKBONE),
                                                 seeds=SEEDS, batch=BATCH, walk_batches=len(walk), frames=sum(len(b.images) for b in walk),
                                                 regimes=walk.num_eras, max_steps=max_steps, freeze_at=FREEZE_AT))
        head_path = settle(index)
        publish('running', 'Evaluating the frozen ViT-B/16 reference')
        bank = AuditBank(pool)
        model = learner()
        model.load_state_dict(torch.load(head_path, map_location='cpu', weights_only=True), strict=False)
        result, anchor = audit(model, bank, None)
        write_readout('frozen', 'shared', 0, dict(frames=0, updates=0, seconds=0.), result)
        del model
        for seed in SEEDS:
            for arm in ('conservative', 'aggressive', 'head-only', 'periodic', 'native-dino'):
                run_arm(arm, seed, index, bank, anchor, head_path, max_steps)
                if arm == 'conservative':
                    freeze_reference(seed, index, max_steps)
        publish('complete', 'Phase A fixed-policy trajectories saved')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-steps', type=int, default=0, help='Limit development drive steps for an execution check')
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'phase-a.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            main(args.max_steps)
        except StopRequested:
            publish('stopped', 'Stopped at the last durable checkpoint')
        except Exception as error:
            publish('failed', 'Phase A worker stopped', error=str(error))
            raise
