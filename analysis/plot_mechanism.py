"""Combined mechanism figure: success per prior and noise-sampling mode, one panel per env.

    python analysis/plot_mechanism.py --out results/eval_sampling/mechanism.png

Reads every results/eval_sampling/eval_sampling_<env>_<prior>_sd<seed>.csv (from analysis/eval_sampling.py).
Each bar = mean over checkpoints and seeds; error bar = std over seeds of the per-seed checkpoint mean.
Mode labels: flow is evaluated with z stochastic / zero / mean-over-z; MIP and regression as trained
(deterministic) and with Gaussian action noise added at deployment.
"""

import argparse
import csv
import glob
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from plot_eval import COLORS, PRIORS

p = argparse.ArgumentParser()
p.add_argument('--dir', default='results/eval_sampling')
p.add_argument('--out', required=True)
args = p.parse_args()

# (env, prior, mode, seed) -> list of success over checkpoints
cells = defaultdict(list)
for path in sorted(glob.glob(f'{args.dir}/eval_sampling_*_sd*.csv')):
    with open(path) as f:
        for r in csv.DictReader(f):
            cells[(r['env'], r['prior'], r['mode'], r['seed'])].append(float(r['success']))
envs = sorted({e for e, *_ in cells})

LABEL = {'stochastic': 'z ~ N(0,I)', 'zero': 'z = 0', 'mean': 'mean over z'}


def label(prior, mode):
    if mode.startswith('noise'):
        return f'+ noise {mode[5:]}'
    if prior != 'flow' and mode == 'stochastic':
        return 'as trained'
    return LABEL[mode]


fig, axes = plt.subplots(1, len(envs), figsize=(4.8 * len(envs), 4), sharey=True, squeeze=False)
for ax, env in zip(axes[0], envs):
    x, ticks = 0, []
    for prior in PRIORS:
        modes = list(dict.fromkeys(m for e, pr, m, _ in cells if e == env and pr == prior))
        modes.sort(key=lambda m: (m != 'stochastic', m))  # as-trained first
        for i, mode in enumerate(modes):
            per_seed = [np.mean(v) for (e, pr, m, _), v in cells.items() if (e, pr, m) == (env, prior, mode)]
            ax.bar(x, np.mean(per_seed), yerr=np.std(per_seed), color=COLORS[prior], alpha=1.0 if i == 0 else 0.45,
                   width=0.8, capsize=3, edgecolor=COLORS[prior])  # fmt: skip
            ax.text(x, 0.02, label(prior, mode), rotation=90, ha='center', va='bottom', fontsize=7, color='white')
            ticks.append((x, prior if i == len(modes) // 2 else ''))
            x += 1
        x += 0.8
    ax.set_xticks([t for t, _ in ticks])
    ax.set_xticklabels([n for _, n in ticks], fontsize=9)
    ax.set(title=env.replace('-singletask-v0', ''), ylim=(0, 1.02))
    ax.grid(axis='y', alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)
axes[0][0].set_ylabel('success (mean over ckpts 200k-1M and seeds)')
fig.suptitle('Deployment-time stochasticity: flow with its sampling removed vs. deterministic priors with noise added')
fig.tight_layout()
fig.savefig(args.out, dpi=150)
print('wrote', args.out)
