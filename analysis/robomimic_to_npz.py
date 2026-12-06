"""Download robomimic low-dim hdf5 datasets and write <name>.npz / <name>-val.npz for multimodality.py.

Observations concatenate robomimic's standard low-dim keys (object, eef pos, eef quat, gripper qpos). The val file is
robomimic's own `mask/valid` demos (10%), so val states come from demos the k-NN never sees. `episodes` holds the demo
index (for --distinct_episodes). No robomimic / robosuite install needed.

    python analysis/robomimic_to_npz.py --data /vol/robomimic --names lift-ph lift-mh
"""

import argparse
import os
import urllib.request

import h5py
import numpy as np

BASE = 'https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/main/v1.5'
OBS_KEYS = ['object', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos']

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--names', nargs='+', required=True, help='<task>-<type>, e.g. lift-ph, can-mh, square-mh')
args = p.parse_args()
os.makedirs(args.data, exist_ok=True)

for name in args.names:
    task, kind = name.split('-')
    h5 = f'{args.data}/{name}.hdf5'
    if not os.path.exists(h5):
        urllib.request.urlretrieve(f'{BASE}/{task}/{kind}/low_dim_v15.hdf5', h5)
    with h5py.File(h5, 'r') as f:
        valid = {m.decode() for m in f['mask/valid'][:]}
        out = {False: ([], [], []), True: ([], [], [])}
        for i, demo in enumerate(sorted(f['data'], key=lambda d: int(d.split('_')[1]))):
            g = f[f'data/{demo}']
            obs = np.concatenate([g[f'obs/{k}'][:] for k in OBS_KEYS], axis=1)
            o, a, e = out[demo in valid]
            o.append(obs)
            a.append(g['actions'][:])
            e.append(np.full(len(obs), i))
    for is_val, suffix in [(False, ''), (True, '-val')]:
        o, a, e = (np.concatenate(x) for x in out[is_val])
        np.savez(f'{args.data}/{name}{suffix}.npz', observations=o, actions=a, episodes=e)
    n_train, n_val = len(out[False][0]), len(out[True][0])
    print(f'{name}: {n_train} train / {n_val} val demos, obs {o.shape[1]}, act {a.shape[1]}')
