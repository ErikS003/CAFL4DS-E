"""Eight-view label-free diagnostics for the revised E202D study.

LiDAR follows Thilak et al., ICLR 2024, arXiv:2312.04000. The regularizer
is scaled by mean within-image variance and its sensitivity is recorded.
"""

import numpy as np
import torch
from torch.nn.functional import cosine_similarity, log_softmax, normalize

import run_e202_phase_bc as b


a = b.a
REGULARIZERS = (.001, .01, .1)
SCALARS = ('rank', 'centered_rank', 'dispersion', 'projector_rank', 'margin', 'soft_retrieval',
           'alignment', 'neighbors', 'lidar', 'spectrum_strength')
OUTPUTS = (*SCALARS, *(f'block_{i:02}' for i in range(1, 13)), 'output')
LEARNING = ('lidar', 'spectrum_strength', 'soft_retrieval', 'margin', 'alignment')


def lidar(z, regularizer=.01):
    """Compute the nonzero generalized discriminant spectrum from image/view groups."""
    z = z.double()
    n, q, d = z.shape
    means = z.mean(1)
    residual = (z - means[:, None]).reshape(-1, d)
    within = residual.T @ residual / (n * (q - 1))
    scale = float(within.trace() / d)
    centered = means - means.mean(0)
    if centered.square().sum() <= 1e-20:
        return dict(lidar=0., spectrum_strength=0., eigenvalues=[0.], within_scale=scale, ceiling=min(d, n-1))
    ridge = max(1e-12, scale * regularizer)
    factor = torch.linalg.cholesky(within + torch.eye(d, dtype=z.dtype) * ridge)
    whitened = torch.linalg.solve_triangular(factor, centered.T, upper=False) / np.sqrt(n - 1)
    # This Gram matrix has the same nonzero eigenvalues as W^-1/2 B W^-1/2.
    eigenvalues = torch.linalg.eigvalsh(whitened.T @ whitened).clamp_min(0.)
    eigenvalues = eigenvalues[eigenvalues > max(float(eigenvalues.max()) * 1e-10, 1e-15)]
    probabilities = eigenvalues / eigenvalues.sum()
    return dict(lidar=float(torch.exp(-(probabilities * probabilities.log()).sum())),
                spectrum_strength=float(torch.log1p(eigenvalues).sum()),
                eigenvalues=eigenvalues.tolist(), within_scale=scale, ceiling=min(d, n-1))


class MultiViewPanel:
    def __init__(self, images, seed, reference=None, views=8):
        self.images = images
        self.seed = seed
        self.views = views
        self.reference = reference
        self.transform = a.v2.Compose([a.v2.RandomResizedCrop(224, scale=(.85, 1.), antialias=True),
                                       a.v2.RandomHorizontalFlip(), a.v2.ColorJitter(.10, .10)])

    @torch.no_grad()
    def extract(self, model, *, full=True):
        model.eval()
        blocks = [[] for _ in model.encoder.blocks] if full else None
        plain = a.encode(model, self.images, blocks)
        features = []
        with torch.random.fork_rng(devices=[]):
            for view in range(self.views):
                torch.manual_seed(self.seed + view)
                augmented = torch.stack([self.transform(image) for image in self.images])
                features.append(a.encode(model, augmented))
        group = torch.stack(features, dim=1)
        return dict(plain=plain, views=group,
                    layers=[torch.cat(parts) for parts in blocks] if blocks is not None else [])

    @torch.no_grad()
    def score(self, model, embeddings, *, sensitivity=False):
        plain, views = embeddings['plain'], embeddings['views']
        if self.reference is None:
            self.reference = embeddings
        similarity = normalize(views[:, 0]) @ normalize(views[:, 1]).T
        diagonal = torch.eye(len(plain), dtype=torch.bool)
        negatives = similarity.masked_fill(diagonal, -torch.inf)
        margin = similarity.diagonal() - torch.maximum(negatives.amax(0), negatives.amax(1))
        soft = ((log_softmax(similarity / .1, dim=0).diagonal().exp().mean() +
                 log_softmax(similarity / .1, dim=1).diagonal().exp().mean()) / 2)
        unit = normalize(plain)

        def neighbors(z):
            z = normalize(z)
            return (z @ z.T).masked_fill(diagonal, -torch.inf).topk(min(10, len(z)-1)).indices

        overlap = (neighbors(plain)[:, :, None] == neighbors(self.reference['plain'])[:, None, :]).any(2)
        p1, p2, projected = [model.projector(x.to(a.DEVICE)) for x in (views[:, 0], views[:, 1], plain)]
        agreement = (cosine_similarity(model.predictor(p1), p2).mean() +
                     cosine_similarity(model.predictor(p2), p1).mean()) * .5
        result = dict(rank=a.measurements.rankme(plain), centered_rank=a.measurements.rankme(plain-plain.mean(0)),
                      projector_rank=a.measurements.rankme(projected.cpu()),
                      dispersion=float(unit.var(0, unbiased=False).sum()), margin=float(margin.mean()),
                      soft_retrieval=float(soft), alignment=float(agreement), neighbors=float(overlap.float().mean()),
                      **{key: max(0., 1.-a.measurements.linear_cka(ref, current)) for key, ref, current in
                         zip(b.TARGETS[2:], [*self.reference['layers'], self.reference['plain']],
                             [*embeddings['layers'], plain], strict=True)})
        spectrum = lidar(views)
        result.update({key: spectrum[key] for key in ('lidar', 'spectrum_strength')})
        result['lidar_ceiling'] = spectrum['ceiling']
        if sensitivity:
            result['regularization'] = {str(value): lidar(views, value)['lidar'] for value in REGULARIZERS}
            result['four_views'] = lidar(views[:, :4])['lidar']
            subsets = np.random.default_rng(202409).permutation(len(views))
            result['subset_lidar'] = [lidar(views[part])['lidar'] for part in np.array_split(subsets, 2)]
        return result

    def measure(self, model, *, sensitivity=False):
        features = self.extract(model)
        return self.score(model, features, sensitivity=sensitivity), features


def make_panels(pool, model, *, smoke=False, include_offline=True):
    files = a.read(b.OUT / 'health-panels.json')
    count = 16 if smoke else 128
    panels = {bank: MultiViewPanel(a.decode(pool, [a.DATA/'images'/'100k'/'val'/name for name in names[:count]]), seed)
              for (bank, names), seed in zip(files.items(), (202801, 202901), strict=True)}
    initial = {bank: panel.measure(model, sensitivity=True)[0] for bank, panel in panels.items()}
    if not include_offline:
        return panels, initial, None, []
    external = a.read(a.OUT/'phase-a-validation-split.json')
    excluded = {name.split('-')[0] for names in (external['fit'], external['test'], *files.values()) for name in names}
    candidates = sorted((a.DATA/'images'/'100k'/'val').glob('*.jpg'))
    rng = np.random.default_rng(2021001)
    selected = []
    for index in rng.permutation(len(candidates)):
        path = candidates[index]
        prefix = path.stem.split('-')[0]
        if prefix not in excluded:
            selected.append(path)
            excluded.add(prefix)
        if len(selected) == (32 if smoke else 512):
            break
    if len(selected) != (32 if smoke else 512):
        raise ValueError('There are too few disjoint clip prefixes for the offline LiDAR bank')
    offline = MultiViewPanel(a.decode(pool, selected), 2021101)
    return panels, initial, offline, [p.name for p in selected]
