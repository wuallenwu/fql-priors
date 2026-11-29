"""Plot rollout-state action-support results (action_support.py --rollout_episodes) per prior over training.

    python analysis/plot_rollout.py results/action_support/rollout_scene-play-singletask-v0_*.csv \
        --val_state_dist 1.99 --out results/action_support/rollout_scene-play-singletask-v0.png

Panels (mean +- std over seeds): success of the rollout episodes; distance of visited states to the k nearest
training states (dashed: same quantity for held-out dataset states, from analysis/multimodality.py);
distance of one-step actions to the nearest dataset action at nearby states; Q(one-step action) minus
Q(action at the nearest training state), both evaluated at the visited states by the run's own critic.
"""

import argparse
import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from plot_eval import COLORS, PRIORS

p = argparse.ArgumentParser()
p.add_argument('csvs', nargs='+')
p.add_argument('--val_state_dist', type=float, default=None, help='reference: state_dist at held-out dataset states')
p.add_argument('--out', required=True)
args = p.parse_args()

rows = []
for path in args.csvs:
    with open(path) as f:
        rows += list(csv.DictReader(f))
envs = {r['env'] for r in rows}
assert len(envs) == 1, envs
env = envs.pop()

PANELS = [
    ('rollout success', lambda r: float(r['rollout_success'])),
    ('visited states: distance to k nearest training states', lambda r: float(r['state_dist'])),
    ('one-step action: distance to nearby dataset actions', lambda r: float(r['onestep_dist'])),
    ('Q(one-step) - Q(nearest dataset action) at visited states', lambda r: float(r['q_onestep']) - float(r['q_data'])),
]  # fmt: skip

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, (title, f) in zip(axes.flat, PANELS):
    for prior in PRIORS:
        by_step = defaultdict(list)
        for r in rows:
            if r['prior'] == prior:
                by_step[int(r['step'])].append(f(r))
        if not by_step:
            continue
        steps = np.array(sorted(by_step))
        mu = np.array([np.mean(by_step[s]) for s in steps])
        sd = np.array([np.std(by_step[s]) for s in steps])
        ax.plot(
            steps / 1e6, mu, color=COLORS[prior], lw=2, marker='o', ms=4, label=f'{prior} (n={len(by_step[steps[0]])})'
        )
        ax.fill_between(steps / 1e6, mu - sd, mu + sd, color=COLORS[prior], alpha=0.15, lw=0)
    if title.startswith('visited states') and args.val_state_dist is not None:
        ax.axhline(args.val_state_dist, color='gray', ls='--', lw=1, label='held-out dataset states')
    ax.set(title=title, xlabel='steps (M)')
    ax.grid(alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)
axes.flat[0].set(ylim=(-0.02, 1.02))
axes.flat[0].legend(frameon=False, fontsize=8)
axes.flat[1].legend(frameon=False, fontsize=8)
fig.suptitle(f'{env}: action support at states visited by the one-step policy (mean +- std over seeds)')
fig.tight_layout()
fig.savefig(args.out, dpi=150)
print('wrote', args.out)
