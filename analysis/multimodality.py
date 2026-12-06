"""Measure state-conditioned action multimodality of OGBench datasets (CPU, reads the raw .npz files).

For held-out (val) states, take the k nearest training states (standardized obs, same k-NN as
analysis/action_support.py) and look at the actions taken there:
  local_spread    std of the k neighbor actions, mean over dims (compare to global_spread = std over the whole dataset)
  centroid_gap    distance from the mean of the k neighbor actions to the nearest of them, divided by the mean
                  nearest-neighbor distance among those k actions. ~1 or below: the mean sits among the data
                  (unimodal); well above 1: the mean lies in a gap between clusters (multimodal). The mean is what
                  a regression prior would output.
  state_dist      mean standardized distance to the k neighbor states (sanity: neighbors are actually close)
With --distinct_episodes (needs an `episodes` array, written by d4rl_to_npz.py), the k neighbors are the nearest
states from k different episodes (searched among the 100k nearest; states with fewer are skipped), so consecutive
steps of one trajectory cannot fill the neighborhood.

    python analysis/multimodality.py --data <dir with <name>.npz and <name>-val.npz> --names scene-play-v0 antmaze-large-navigate-v0
"""

import argparse
import csv
import os

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--names', nargs='+', required=True)
p.add_argument('--n_states', type=int, default=1024)
p.add_argument('--k', type=int, default=10)
p.add_argument('--out', default='results/multimodality')
p.add_argument('--action_dims', default='', help='only these action dims, e.g. 0,1,2,3 (default: all)')
p.add_argument('--distinct_episodes', action='store_true', help='k neighbors from k different training episodes')
p.add_argument('--download', action='store_true', help='download any missing <name>.npz / -val.npz into --data first')
args = p.parse_args()

if args.download:
    import ogbench

    ogbench.download_datasets(args.names, args.data)


def knn(train_obs, query_obs, k, chunk=50_000):
    """Indices of and standardized distances to the k nearest training states, brute force in chunks."""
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
    return np.asarray(best_i), np.sqrt(np.maximum(-np.asarray(best_d), 0))


rows, per_state = [], {}
for name in args.names:
    train = np.load(f'{args.data}/{name}.npz')
    val = np.load(f'{args.data}/{name}-val.npz')
    actions = (
        train['actions'][:, [int(i) for i in args.action_dims.split(',')]] if args.action_dims else train['actions']
    )
    rng = np.random.default_rng(0)
    n = min(args.n_states, len(val['observations']))  # small datasets (D4RL human demos) hold out fewer
    q_idx = rng.choice(len(val['observations']), n, replace=False)
    if args.distinct_episodes:
        cand_idx, cand_dist = knn(train['observations'], val['observations'][q_idx], 100 * args.k)
        nb_idx, nb_dist = [], []
        for ci, cd in zip(cand_idx, cand_dist):
            _, first = np.unique(train['episodes'][ci], return_index=True)
            keep = np.sort(first)[: args.k]  # nearest state of each episode, nearest episodes first
            if len(keep) == args.k:  # else skip the state: fewer than k episodes among the candidates
                nb_idx.append(ci[keep])
                nb_dist.append(cd[keep])
        print(f'{name}: {len(nb_idx)} of {n} states have k distinct episodes among the candidates', flush=True)
        nb_idx, nb_dist = np.stack(nb_idx), np.stack(nb_dist)
        n = len(nb_idx)
    else:
        nb_idx, nb_dist = knn(train['observations'], val['observations'][q_idx], args.k)
    acts = actions[nb_idx]  # (n, k, adim)

    local_spread = acts.std(1).mean(1)  # per state
    centroid = acts.mean(1, keepdims=True)
    centroid_to_nearest = np.linalg.norm(acts - centroid, axis=-1).min(1)
    pair = np.linalg.norm(acts[:, :, None] - acts[:, None], axis=-1)
    np.einsum('nii->ni', pair)[:] = np.inf
    nn_within = pair.min(2).mean(1)
    centroid_gap = centroid_to_nearest / (nn_within + 1e-8)

    # Nulls: k random dataset actions (no state conditioning), and k samples from one isotropic Gaussian
    # (a single noisy mode) for the centroid gap, which is scale-free.
    rand = actions[rng.choice(len(actions), (n, args.k))]
    g = rng.standard_normal((n, args.k, acts.shape[-1]))
    g_pair = np.linalg.norm(g[:, :, None] - g[:, None], axis=-1)
    np.einsum('nii->ni', g_pair)[:] = np.inf
    g_gap = np.linalg.norm(g - g.mean(1, keepdims=True), axis=-1).min(1) / g_pair.min(2).mean(1)
    rows.append(
        {
            'dataset': name, 'adim': acts.shape[-1], 'n_states': n, 'k': args.k,
            'local_spread': local_spread.mean(), 'global_spread': actions.std(0).mean(),
            'random_k_spread': rand.std(1).mean(),
            'centroid_gap': centroid_gap.mean(), 'centroid_gap_median': np.median(centroid_gap),
            'frac_gap_gt_2': (centroid_gap > 2).mean(),
            'gaussian_gap': g_gap.mean(), 'gaussian_frac_gap_gt_2': (g_gap > 2).mean(),
            'state_dist': nb_dist.mean(),
        }
    )  # fmt: skip
    per_state[name] = (local_spread, centroid_gap)
    print(
        {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in rows[-1].items()}, flush=True
    )

os.makedirs(args.out, exist_ok=True)
with open(f'{args.out}/multimodality.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
for name, (ls, cg) in per_state.items():
    ax1.hist(ls, bins=40, alpha=0.5, label=name, density=True)
    ax2.hist(np.clip(cg, 0, 5), bins=40, alpha=0.5, label=name, density=True)
ax1.set(title=f'std of actions at the {args.k} nearest training states', xlabel='local action spread')
ax2.set(title='centroid gap (>1: neighbor mean lies between clusters)', xlabel='centroid gap (clipped at 5)')
for ax in (ax1, ax2):
    ax.grid(alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(f'{args.out}/multimodality.png', dpi=150)
print(f'wrote {args.out}/multimodality.csv and .png')
