"""Summarize eval_sampling.py results: success per sampling mode over training (mean +- std over seeds).

    python analysis/plot_eval_sampling.py results/eval_sampling/eval_sampling_scene-play-singletask-v0_flow_sd*.csv \
        --out results/eval_sampling/eval_sampling_scene-play-singletask-v0_flow.png
"""

import argparse
import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('csvs', nargs='+')
p.add_argument('--out', required=True)
args = p.parse_args()

rows = []
for path in args.csvs:
    with open(path) as f:
        rows += list(csv.DictReader(f))
label = f'{rows[0]["env"]}, {rows[0]["prior"]} prior'
modes = list(dict.fromkeys(r['mode'] for r in rows))  # keep CSV order
by = defaultdict(list)  # (mode, step) -> successes over seeds
for r in rows:
    by[(r['mode'], int(r['step']))].append(float(r['success']))
steps = sorted({s for _, s in by})
n_seeds = len({r['seed'] for r in rows})

fig, ax = plt.subplots(figsize=(6.5, 3.8))
print(f'{label} ({n_seeds} seeds, {rows[0]["episodes"]} episodes per cell)')
print(f'{"step":>6s} ' + ' '.join(f'{m:>16s}' for m in modes))
table = {}
for s in steps:
    cells = []
    for m in modes:
        v = np.array(by[(m, s)])
        table[(m, s)] = (v.mean(), v.std())
        cells.append(f'{v.mean():6.2f} +- {v.std():4.2f}')
    print(f'{s // 1000:>5d}k ' + ' '.join(f'{c:>16s}' for c in cells))
overall = {m: np.mean([by[(m, s)] for s in steps]) for m in modes}
print(f'{"mean":>6s} ' + ' '.join(f'{overall[m]:16.2f}' for m in modes))

for m in modes:
    mu = np.array([table[(m, s)][0] for s in steps])
    sd = np.array([table[(m, s)][1] for s in steps])
    ax.plot(np.array(steps) / 1e6, mu, marker='o', ms=4, lw=2, label=m)
    ax.fill_between(np.array(steps) / 1e6, mu - sd, mu + sd, alpha=0.15, lw=0)
ax.set(
    title=f'{label}: success by noise-sampling mode (n={n_seeds})',
    xlabel='steps (M)',
    ylabel='success',
    ylim=(-0.02, 1.02),
)
ax.grid(alpha=0.25)
ax.spines[['top', 'right']].set_visible(False)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(args.out, dpi=150)
print('wrote', args.out)
