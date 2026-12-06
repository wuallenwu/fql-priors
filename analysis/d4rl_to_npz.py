"""Download D4RL hdf5 datasets and write <name>.npz / <name>-val.npz (observations, actions, episodes) for multimodality.py.

No d4rl / mujoco-py needed. Episodes end at `timeouts` or `terminals`; a random 10% of episodes (at least 1) go to
the val file, so val states come from episodes the k-NN never sees.

    python analysis/d4rl_to_npz.py --data /vol/d4rl --names pen-cloned-v1 kitchen-mixed-v0
"""

import argparse
import os
import urllib.request

import h5py
import numpy as np

BASE = 'http://rail.eecs.berkeley.edu/datasets/offline_rl'
URLS = {
    'kitchen-complete-v0': f'{BASE}/kitchen/mini_kitchen_microwave_kettle_light_slider-v0.hdf5',
    'kitchen-partial-v0': f'{BASE}/kitchen/kitchen_microwave_kettle_light_slider-v0.hdf5',
    'kitchen-mixed-v0': f'{BASE}/kitchen/kitchen_microwave_kettle_bottomburner_light-v0.hdf5',
    'antmaze-large-diverse-v2': f'{BASE}/ant_maze_v2/Ant_maze_hardest-maze_noisy_multistart_True_multigoal_True_sparse_fixed.hdf5',
}
for task in ['pen', 'hammer', 'door', 'relocate']:
    for kind in ['human', 'cloned']:
        URLS[f'{task}-{kind}-v1'] = f'{BASE}/hand_dapg_v1/{task}-{kind}-v1.hdf5'

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--names', nargs='+', required=True, choices=sorted(URLS))
args = p.parse_args()
os.makedirs(args.data, exist_ok=True)

for name in args.names:
    h5 = f'{args.data}/{name}.hdf5'
    if not os.path.exists(h5):
        urllib.request.urlretrieve(URLS[name], h5)
    with h5py.File(h5, 'r') as f:
        obs, acts = f['observations'][:], f['actions'][:]
        ends = np.zeros(len(obs), bool)
        for key in ['timeouts', 'terminals']:
            if key in f:
                ends |= f[key][:].astype(bool)
    ends[-1] = True
    episode = np.concatenate([[0], np.cumsum(ends)[:-1]])
    n_ep = episode.max() + 1
    val_eps = np.random.default_rng(0).choice(n_ep, max(1, n_ep // 10), replace=False)
    is_val = np.isin(episode, val_eps)
    np.savez(f'{args.data}/{name}.npz', observations=obs[~is_val], actions=acts[~is_val], episodes=episode[~is_val])
    np.savez(f'{args.data}/{name}-val.npz', observations=obs[is_val], actions=acts[is_val], episodes=episode[is_val])
    print(
        f'{name}: {len(obs)} transitions, {n_ep} episodes ({len(val_eps)} val), obs {obs.shape[1]}, act {acts.shape[1]}'
    )
