"""Bar chart of final success per prior on all five envs: the midway grid plus pointmaze (alpha 3).

    python analysis/plot_summary_all.py --out poster/figs/summary_all.pdf

Per-seed score = mean of the last 3 evals; bar = mean over seeds, error bar = std, dots = seeds (as in
plot_summary.py). Midway envs use FQL's published alpha (results/midway/); pointmaze has no published
setting and uses alpha 3 for every prior (results/pointmaze/<env>/<prior>/alpha3/).
"""

import argparse
import csv
import glob

import matplotlib.pyplot as plt
import numpy as np
from plot_eval import COLORS, PRIORS

ENVS = [  # (label, run-dir glob with {prior})
    ('cube-single', 'results/midway/cube-single-play-singletask-v0/{prior}/sd*'),
    ('scene-play', 'results/midway/scene-play-singletask-v0/{prior}/sd*'),
    ('antmaze-large', 'results/midway/antmaze-large-navigate-singletask-v0/{prior}/sd*'),
    ('pointmaze-medium', 'results/pointmaze/pointmaze-medium-navigate-singletask-v0/{prior}/alpha3/sd*'),
    ('pointmaze-large', 'results/pointmaze/pointmaze-large-navigate-singletask-v0/{prior}/alpha3/sd*'),
]

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
args = p.parse_args()

fig, ax = plt.subplots(figsize=(8, 3.4))
width = 0.26
for j, prior in enumerate(PRIORS):
    for i, (label, pattern) in enumerate(ENVS):
        scores = []
        for d in sorted(glob.glob(pattern.format(prior=prior))):
            with open(f'{d}/eval.csv') as f:
                rows = list(csv.DictReader(f))
            scores.append(np.mean([float(r['evaluation/success']) for r in rows[-3:]]))
        x = i + (j - 1) * width
        ax.bar(x, np.mean(scores), width * 0.9, color=COLORS[prior], label=prior if i == 0 else None)
        ax.errorbar(x, np.mean(scores), yerr=np.std(scores), color='black', capsize=3, lw=1)
        ax.scatter(np.full(len(scores), x), scores, color='black', s=8, zorder=3)
        ax.text(x, 1.02, f'{np.mean(scores):.2f}', ha='center', va='bottom', fontsize=7)
        print(f'{label:17s} {prior:10s} n={len(scores)} last-3 {np.mean(scores):.2f} +- {np.std(scores):.2f}')
ax.axvline(2.5, color='black', alpha=0.25, lw=1, ls='--')
ax.text(1.0, -0.2, 'unimodal data', ha='center', fontsize=8, color='0.35', transform=ax.get_xaxis_transform())
ax.text(3.5, -0.2, 'multimodal data', ha='center', fontsize=8, color='0.35', transform=ax.get_xaxis_transform())
ax.set_xticks(np.arange(len(ENVS)))
ax.set_xticklabels([label for label, _ in ENVS], fontsize=8)
ax.set_ylim(0, 1.12)
ax.set_ylabel('success (mean of last 3 evals)', fontsize=8)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False, fontsize=8)
ax.spines[['top', 'right']].set_visible(False)
ax.grid(axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(args.out)
print('wrote', args.out)
