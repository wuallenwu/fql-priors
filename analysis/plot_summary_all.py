"""Bar chart of final success per prior on all five envs: the midway grid plus pointmaze (alpha 3).

    python analysis/plot_summary_all.py --out poster/figs/summary_all.pdf

Per-seed score = mean of the last 3 evals; bar = mean over seeds, error bar = std, dots = seeds (as in
plot_summary.py). The multimodal (pointmaze) groups are shaded and the unimodal ones faded: only the
multimodal datasets test the hypothesis. Pointmaze groups are annotated with the number of evals at 0 success from step 200k on, per
prior (before that every prior is still at 0). Midway envs use FQL's published alpha (results/midway/); pointmaze has no published
setting and uses alpha 3 for every prior (results/pointmaze/<env>/<prior>/alpha3/).
"""

import argparse
import csv
import glob

import matplotlib.pyplot as plt
import numpy as np
from plot_eval import COLORS, PRIORS

ENVS = [  # (label, run-dir glob with {prior}); multimodal first, since only those test the hypothesis
    ('pointmaze-medium', 'results/pointmaze/pointmaze-medium-navigate-singletask-v0/{prior}/alpha3/sd*'),
    ('pointmaze-large', 'results/pointmaze/pointmaze-large-navigate-singletask-v0/{prior}/alpha3/sd*'),
    ('scene-play', 'results/midway/scene-play-singletask-v0/{prior}/sd*'),
    ('cube-single', 'results/midway/cube-single-play-singletask-v0/{prior}/sd*'),
    ('antmaze-large', 'results/midway/antmaze-large-navigate-singletask-v0/{prior}/sd*'),
]
N_MULTI = 2  # the first N_MULTI envs are the multimodal ones

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
args = p.parse_args()

fig, ax = plt.subplots(figsize=(7.5, 4.6))
width = 0.26
zeros = {}  # (env index, prior) -> (evals at 0 success from step 200k on, total such evals)
for j, prior in enumerate(PRIORS):
    for i, (label, pattern) in enumerate(ENVS):
        scores = []
        z = n = 0
        for d in sorted(glob.glob(pattern.format(prior=prior))):
            with open(f'{d}/eval.csv') as f:
                rows = list(csv.DictReader(f))
            scores.append(np.mean([float(r['evaluation/success']) for r in rows[-3:]]))
            late = [float(r['evaluation/success']) for r in rows if float(r['step']) >= 200_000]
            z += sum(x == 0 for x in late)
            n += len(late)
        zeros[i, prior] = (z, n)
        x = i + (j - 1) * width
        fade = 1.0 if i < N_MULTI else 0.35  # unimodal datasets recede; the multimodal ones carry the result
        ax.bar(x, np.mean(scores), width * 0.9, color=COLORS[prior], alpha=fade, label=prior if i == 0 else None)
        ax.errorbar(x, np.mean(scores), yerr=np.std(scores), color='black', alpha=fade, capsize=3, lw=1)
        ax.scatter(np.full(len(scores), x), scores, color='black', alpha=fade, s=8, zorder=3)
        print(f'{label:17s} {prior:10s} n={len(scores)} last-3 {np.mean(scores):.2f} +- {np.std(scores):.2f}', end=' ')
        print(f'zero evals (step>=200k) {z}/{n}')
for i, (label, _) in enumerate(ENVS):
    if label.startswith('pointmaze'):
        counts = ' / '.join(str(zeros[i, prior][0]) for prior in PRIORS)
        ax.text(i, 1.04, f'evals scoring 0\n{counts}', ha='center', va='bottom', fontsize=10)
ax.axvline(N_MULTI - 0.5, color='black', alpha=0.25, lw=1, ls='--')
ax.axvspan(-0.5, N_MULTI - 0.5, color='#fdf1d8', zorder=0)
ax.text(3.0, -0.25, 'unimodal data', ha='center', fontsize=11, color='0.35', transform=ax.get_xaxis_transform())
ax.text(
    0.5,
    -0.25,
    'multimodal data',
    ha='center',
    fontsize=11,
    color='black',
    fontweight='bold',
    transform=ax.get_xaxis_transform(),
)
ax.set_xlim(-0.5, len(ENVS) - 0.5)
ax.set_xticks(np.arange(len(ENVS)))
ax.set_xticklabels([label.replace('-', '-\n', 1) for label, _ in ENVS], fontsize=11)
ax.tick_params(axis='y', labelsize=10)
ax.set_ylim(0, 1.25)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.set_ylabel('success (last 3 evals)', fontsize=11)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=3, frameon=False, fontsize=11)
ax.spines[['top', 'right']].set_visible(False)
ax.grid(axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(args.out, bbox_inches='tight')
print('wrote', args.out)
