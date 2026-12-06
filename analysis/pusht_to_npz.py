"""Convert Diffusion Policy's Push-T demos (pusht_cchi_v7_replay.zarr) to <out>/pusht.npz / pusht-val.npz for
multimodality.py.

Observations: agent xy, block xy, cos / sin of the block angle (the raw angle wraps). Actions: the 2-D target
position of the pusher. A random 10% of episodes go to the val file; `episodes` holds the episode index.
Needs zarr, which the Modal image does not have, so run it locally (e.g. `uv run --with zarr --with numpy`) and upload
the npz files to the volume.

    python analysis/pusht_to_npz.py --zarr pusht/pusht_cchi_v7_replay.zarr --out <dir>
"""

import argparse
import os

import numpy as np
import zarr

p = argparse.ArgumentParser()
p.add_argument('--zarr', required=True)
p.add_argument('--out', required=True)
args = p.parse_args()

root = zarr.open(args.zarr, mode='r')
state, actions = root['data/state'][:], root['data/action'][:]
ends = root['meta/episode_ends'][:]
obs = np.concatenate([state[:, :4], np.cos(state[:, 4:5]), np.sin(state[:, 4:5])], axis=1)
episodes = np.searchsorted(ends, np.arange(len(obs)), side='right')
n_ep = len(ends)
val_eps = np.random.default_rng(0).choice(n_ep, max(1, n_ep // 10), replace=False)
is_val = np.isin(episodes, val_eps)
os.makedirs(args.out, exist_ok=True)
for mask, suffix in [(~is_val, ''), (is_val, '-val')]:
    np.savez(f'{args.out}/pusht{suffix}.npz', observations=obs[mask], actions=actions[mask], episodes=episodes[mask])
print(
    f'pusht: {len(obs)} transitions, {n_ep} episodes ({len(val_eps)} val), obs {obs.shape[1]}, act {actions.shape[1]}'
)
