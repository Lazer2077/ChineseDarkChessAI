"""Opponent-adjusted Bradley–Terry score fit; a draw contributes half a point."""
import gzip
import json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
plan = json.loads((here / 'evidence/field-plan.json').read_text())
opponents = sorted(plan['opponents'])
n = len(plan['seeds'])
points = np.zeros((n, len(opponents), 2))
counts = np.zeros_like(points)
with gzip.open(here / 'evidence/field-games.jsonl.gz', 'rt') as raw:
    for line in raw:
        g = json.loads(line)
        cell = (g['layout'], opponents.index(g['opponent']), plan['arms'].index(g['arm']))
        red = {'BLACK_LOSES': 1, 'RED_LOSES': 0, 'DRAW': .5}[g['status']]
        points[cell] += red if g['seat'] == 0 else 1-red
        counts[cell] += 1
assert (counts == 2).all()
# One intercept per opponent, one shared log-odds effect for switching engines.
design = np.repeat(np.eye(len(opponents)), 2, axis=0)
design = np.column_stack([design, np.tile([0, 1], len(opponents))])
def fit(indices):
    rate = points[indices].mean(axis=1).reshape(len(indices), -1) / 2
    beta = np.zeros((len(indices), design.shape[1]))
    for _ in range(40):
        predicted = 1 / (1 + np.exp(-(beta @ design.T)))
        gradient = (rate - predicted) @ design
        weights = predicted * (1 - predicted)
        curvature = np.einsum('ri,br,rj->bij', design, weights, design)
        # An all-wins bootstrap stratum sends its nuisance intercept to infinity.
        step = np.linalg.solve(curvature + 1e-12*np.eye(design.shape[1]), gradient[..., None])[..., 0]
        beta += step
        if np.max(abs(step[:, -1])) < 1e-10:
            break
    return beta[:, -1] * 400 / np.log(10)
rng = np.random.default_rng(20261203)
samples = np.concatenate([fit(rng.integers(n, size=(250,n))) for _ in range(40)])
print(json.dumps(dict(delta_elo=fit(np.arange(n)[None, :]).item(),
                      ci95=np.quantile(samples,[.025,.975]).tolist(), layouts=n,
                      bootstraps=len(samples)), indent=2))
