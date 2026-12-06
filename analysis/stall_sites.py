"""Where do policies stall in a maze? (test 3b: are failures at forks / multimodal states?)

Reads stuck.py CSVs (stall_obs / visit_obs columns, xy observations) and, for three groups of states,
  stall    start of the longest windowed stall in each failed episode
  visit    one random step of each episode (where the policy goes, failed or not)
  data     random held-out dataset states (where the data goes)
reports per (prior, mode, group):
  frac_fork      fraction in maze cells with >= 3 open neighbors (junctions); frac_dead_end with 1
  centroid_gap   mean dataset centroid gap at those states (k-NN actions, as in multimodality.py); frac_gap_gt_2
Also writes a map of stall sites over the maze.

    python analysis/stall_sites.py --csvs /vol/analysis/sites_*.csv --dataset pointmaze-large-navigate-v0 \
        --data /vol/ogbench/data --out /vol/analysis/stall_sites
"""

import argparse
import csv
import glob
import os

import gymnasium
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import ogbench

p = argparse.ArgumentParser()
p.add_argument('--csvs', nargs='+', required=True, help='stuck.py CSVs (globs ok)')
p.add_argument('--dataset', required=True, help='dataset name, e.g. pointmaze-large-navigate-v0')
p.add_argument('--data', required=True)
p.add_argument('--k', type=int, default=10)
p.add_argument('--n_data', type=int, default=1024)
p.add_argument('--out', required=True)
args = p.parse_args()

if not os.path.exists(f'{args.data}/{args.dataset}.npz'):
    ogbench.download_datasets([args.dataset], args.data)
train = np.load(f'{args.data}/{args.dataset}.npz')
val = np.load(f'{args.data}/{args.dataset}-val.npz')
maze = gymnasium.make(args.dataset.replace('-navigate', '')).unwrapped
open_cell = maze.maze_map == 0


def degree(xy):
    i, j = maze.xy_to_ij(xy)
    return sum(open_cell[i + di, j + dj] for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)))


def knn(train_obs, query_obs, k, chunk=50_000):
    """Indices of the k nearest training states (standardized obs), brute force in chunks; as in multimodality.py."""
    obs = jnp.asarray(train_obs)
    mu, sd = obs.mean(0), obs.std(0) + 1e-6
    q = (jnp.asarray(query_obs) - mu) / sd
    best_d, best_i = None, None
    for start in range(0, obs.shape[0], chunk):
        c = (obs[start : start + chunk] - mu) / sd
        d = (q**2).sum(1)[:, None] - 2 * q @ c.T + (c**2).sum(1)[None]
        neg, idx = jax.lax.top_k(-d, k)
        idx = idx + start
        if best_d is not None:
            neg, j = jax.lax.top_k(jnp.concatenate([best_d, neg], 1), k)
            idx = jnp.take_along_axis(jnp.concatenate([best_i, idx], 1), j, 1)
        best_d, best_i = neg, idx
    return np.asarray(best_i)


def centroid_gap(query_obs):
    acts = train['actions'][knn(train['observations'], query_obs, args.k)]
    to_nearest = np.linalg.norm(acts - acts.mean(1, keepdims=True), axis=-1).min(1)
    pair = np.linalg.norm(acts[:, :, None] - acts[:, None], axis=-1)
    np.einsum('nii->ni', pair)[:] = np.inf
    return to_nearest / (pair.min(2).mean(1) + 1e-8)


def parse(s):
    return np.array([float(x) for x in s.split()])


groups = {}  # (prior, mode, group) -> array of obs
for path in sorted(x for pat in args.csvs for x in glob.glob(pat)):
    with open(path) as f:
        for r in csv.DictReader(f):
            key = (r['prior'], r['mode'])
            groups.setdefault((*key, 'visit'), []).append(parse(r['visit_obs']))
            if r['success'] == '0.0' and r['stall_obs']:
                groups.setdefault((*key, 'stall'), []).append(parse(r['stall_obs']))
data_idx = np.random.default_rng(0).choice(len(val['observations']), args.n_data, replace=False)
groups[('dataset', '-', 'data')] = list(val['observations'][data_idx])

rows = []
for (prior, mode, group), obs in sorted(groups.items()):
    obs = np.stack(obs)
    deg = np.array([degree(o[:2]) for o in obs])
    gap = centroid_gap(obs)
    rows.append(
        {
            'prior': prior, 'mode': mode, 'group': group, 'n': len(obs),
            'frac_fork': float((deg >= 3).mean()), 'frac_dead_end': float((deg == 1).mean()),
            'centroid_gap': float(gap.mean()), 'frac_gap_gt_2': float((gap > 2).mean()),
        }
    )  # fmt: skip
    print(rows[-1], flush=True)

os.makedirs(args.out, exist_ok=True)
with open(f'{args.out}/stall_sites.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

stall_keys = sorted(k for k in groups if k[2] == 'stall')
fig, axes = plt.subplots(1, len(stall_keys), figsize=(4 * len(stall_keys), 3.4), squeeze=False)
for ax, key in zip(axes[0], stall_keys):
    for i, j in zip(*np.nonzero(~open_cell)):
        x, y = maze.ij_to_xy((i, j))
        u = maze._maze_unit
        ax.add_patch(plt.Rectangle((x - u / 2, y - u / 2), u, u, color='0.8'))
    xy = np.stack(groups[key])[:, :2]
    ax.scatter(xy[:, 0], xy[:, 1], s=6, alpha=0.5)
    ax.set(title=f'{key[0]} ({key[1]}): {len(xy)} stalls', aspect='equal')
    ax.autoscale()
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
fig.savefig(f'{args.out}/stall_sites.png', dpi=150)
print(f'wrote {args.out}/stall_sites.csv and .png')
