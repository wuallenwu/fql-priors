"""Report main figure: per-state multimodality (top) above final success per prior (bottom), one column per dataset.

    python analysis/plot_report_main.py --out report/figs/main_results.pdf

Bottom: per-seed score = mean of the last 3 evals; bar = mean over seeds, error bar = sample std (ddof=1), dots = seeds (as in
plot_summary_all.py), now including both puzzle-4x4 tasks. Top: % of 1024 held-out states with centroid gap > 2
(analysis/multimodality.py, k = 10, all action dims); the two puzzle tasks share one dataset, so one value.
"""

import argparse
import csv
import glob

import matplotlib.pyplot as plt
import numpy as np
from plot_eval import COLORS, PRIORS

# (label, run-dir glob with {prior}, multimodality csv, dataset name in it); multimodal datasets first.
ENVS = [
    (
        'pointmaze-\nmedium',
        'results/pointmaze/pointmaze-medium-navigate-singletask-v0/{prior}/alpha3/sd*',
        'results/multimodality/multimodality.csv',
        'pointmaze-medium-navigate-v0',
    ),
    (
        'pointmaze-\nlarge',
        'results/pointmaze/pointmaze-large-navigate-singletask-v0/{prior}/alpha3/sd*',
        'results/multimodality/multimodality.csv',
        'pointmaze-large-navigate-v0',
    ),
    (
        'puzzle-4x4\ntask 1',
        'results/puzzle4x4_task1_csv/puzzle/{prior}/sd*',
        'results/multimodality_screen2/multimodality.csv',
        'puzzle-4x4-play-v0',
    ),
    (
        'puzzle-4x4\ntask 4',
        'results/puzzle4x4_csv/puzzle/{prior}/sd*',
        'results/multimodality_screen2/multimodality.csv',
        'puzzle-4x4-play-v0',
    ),
    ('scene', 'results/midway/scene-play-singletask-v0/{prior}/sd*', 'results/multimodality/multimodality.csv', 'scene-play-v0'),
    (
        'cube-single',
        'results/midway/cube-single-play-singletask-v0/{prior}/sd*',
        'results/multimodality/multimodality.csv',
        'cube-single-play-v0',
    ),
    (
        'antmaze-\nlarge',
        'results/midway/antmaze-large-navigate-singletask-v0/{prior}/sd*',
        'results/multimodality/multimodality.csv',
        'antmaze-large-navigate-v0',
    ),
]
N_MULTI = 4  # the first N_MULTI columns are multimodal datasets

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
args = p.parse_args()

fig, (top, ax) = plt.subplots(2, 1, figsize=(7.5, 4.2), sharex=True, gridspec_kw={'height_ratios': [1, 3]})
for i, (label, _, mm_csv, name) in enumerate(ENVS):
    with open(mm_csv) as f:
        frac = 100 * float(next(r for r in csv.DictReader(f) if r['dataset'] == name)['frac_gap_gt_2'])
    top.bar(i, frac, 0.5, color='#c41230' if i < N_MULTI else '0.7')
    top.text(i, frac + 0.4, f'{frac:.1f}', ha='center', va='bottom', fontsize=8)
    print(f'{label!r:24s} multimodal {frac:.1f}%')
top.set_ylim(0, 14.5)
top.set_yticks([0, 5, 10])
top.set_ylabel('% states\ngap > 2', fontsize=9)

width = 0.26
for j, prior in enumerate(PRIORS):
    for i, (label, pattern, _, _) in enumerate(ENVS):
        scores = []
        for d in sorted(glob.glob(pattern.format(prior=prior))):
            with open(f'{d}/eval.csv') as f:
                rows = list(csv.DictReader(f))
            scores.append(np.mean([float(r['evaluation/success']) for r in rows[-3:]]))
        x = i + (j - 1) * width
        ax.bar(x, np.mean(scores), width * 0.9, color=COLORS[prior], label=prior if i == 0 else None)
        ax.errorbar(x, np.mean(scores), yerr=np.std(scores, ddof=1), color='black', capsize=2, lw=0.8)
        ax.scatter(np.full(len(scores), x), scores, color='black', s=5, zorder=3)
        print(f'{label!r:24s} {prior:10s} n={len(scores)} last-3 {np.mean(scores):.2f} +- {np.std(scores, ddof=1):.2f}')
for a in (top, ax):
    a.axvspan(-0.5, N_MULTI - 0.5, color='#fdf1d8', zorder=0)
    a.axvline(N_MULTI - 0.5, color='black', alpha=0.25, lw=1, ls='--')
    a.spines[['top', 'right']].set_visible(False)
    a.tick_params(axis='y', labelsize=8)
top.text((N_MULTI - 1) / 2, 12.6, 'multimodal per state', ha='center', fontsize=9, fontweight='bold')
top.text((N_MULTI + len(ENVS) - 1) / 2, 12.6, 'not multimodal', ha='center', fontsize=9, color='0.35')
ax.set_xlim(-0.5, len(ENVS) - 0.5)
ax.set_xticks(np.arange(len(ENVS)))
ax.set_xticklabels([label for label, *_ in ENVS], fontsize=8)
ax.set_ylim(0, 1.15)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.set_ylabel('success (last 3 evals)', fontsize=9)
ax.grid(axis='y', alpha=0.3)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=8)
fig.tight_layout(h_pad=0.4)
fig.savefig(args.out, bbox_inches='tight')
print('wrote', args.out)
