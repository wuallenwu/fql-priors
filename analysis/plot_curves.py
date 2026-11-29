"""Eval-success curves for every configuration in one or more results groups, one panel per env.

    python analysis/plot_curves.py pointmaze --out results/pointmaze/curves.png
    python analysis/plot_curves.py midway flowdet smip --envs scene-play-singletask-v0 --out results/smip/scene.png

A configuration = (prior, distill_z, mip_sample_noise, mip_noise_std, mip_t, alpha); seeds of the same configuration are averaged
(line = mean, band = std, n in the legend). Unlike plot_eval.py this never averages across alphas or variants.
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from plot_eval import COLORS, PRIORS

p = argparse.ArgumentParser()
p.add_argument('groups', nargs='+', help='results/<group> directories to scan')
p.add_argument('--envs', default='', help='comma-separated env filter (default: all)')
p.add_argument('--out', required=True)
args = p.parse_args()

runs = defaultdict(list)  # (env, label, prior) -> list of (steps, success) arrays
for group in args.groups:
    for dirpath, _, files in os.walk(f'results/{group}'):
        if 'flags.json' not in files or 'eval.csv' not in files:
            continue
        with open(f'{dirpath}/flags.json') as f:
            flags = json.load(f)
        a = flags['agent']
        if args.envs and flags['env_name'] not in args.envs.split(','):
            continue
        label = a['prior']
        if a.get('distill_z', 'random') == 'zero':
            label += ' (z=0 distill)'
        if a.get('mip_sample_noise', False):
            label += ' (stochastic)'
        if a.get('mip_noise_std', 0) > 0:
            label += f' +noise {a["mip_noise_std"]:g}'
        if a['prior'] == 'mip' and a.get('mip_t', 0.9) != 0.9:
            label += f' t*={a["mip_t"]:g}'
        label += f' α={a["alpha"]:g}'
        with open(f'{dirpath}/eval.csv') as f:
            rows = [(int(r['step']), float(r['evaluation/success'])) for r in csv.DictReader(f)]
        runs[(flags['env_name'], label, a['prior'])].append(np.array(rows))

envs = sorted({e for e, *_ in runs})
fig, axes = plt.subplots(1, len(envs), figsize=(6 * len(envs), 4), squeeze=False, sharey=True)
STYLES = ['-', '--', ':', '-.']
for ax, env in zip(axes[0], envs):
    per_prior = defaultdict(int)
    for (e, label, prior), rs in sorted(runs.items(), key=lambda kv: (PRIORS.index(kv[0][2]), kv[0][1])):
        if e != env:
            continue
        n = min(len(r) for r in rs)
        steps, ys = rs[0][:n, 0], np.stack([r[:n, 1] for r in rs])
        mu, sd = ys.mean(0), ys.std(0)
        ls = STYLES[per_prior[prior] % len(STYLES)]
        per_prior[prior] += 1
        ax.plot(steps / 1e6, mu, color=COLORS[prior], ls=ls, lw=2, marker='o', ms=3, label=f'{label} (n={len(rs)})')
        if len(rs) > 1:
            ax.fill_between(steps / 1e6, mu - sd, mu + sd, color=COLORS[prior], alpha=0.12, lw=0)
    ax.set(title=env.replace('-singletask-v0', ''), xlabel='steps (M)', ylim=(-0.02, 1.02))
    ax.grid(alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc='lower right')
axes[0][0].set_ylabel('eval success')
fig.tight_layout()
fig.savefig(args.out, dpi=150)
print('wrote', args.out)
