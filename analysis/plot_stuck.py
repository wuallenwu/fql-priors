"""Stall analysis figure: stuck fraction of the one-step policy, failed vs. successful episodes, per checkpoint.

    python analysis/plot_stuck.py results/stuck/stuck_scene_*.csv --out results/stuck/stuck_scene.png

Left: success rate per configuration (prior + deployment mode), checkpoints on x. Middle: mean fraction of stalled
steps per episode (net standardized state displacement over the next 20 steps below 0.1 x the dataset's typical
20-step displacement), failed episodes as filled markers and successful ones as hollow markers. Right: mean longest
stall per episode (steps), same split. Lines average over seeds.
"""

import argparse
import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from plot_eval import COLORS

p = argparse.ArgumentParser()
p.add_argument('csvs', nargs='+')
p.add_argument('--out', required=True)
args = p.parse_args()

rows = []
for f in args.csvs:
    with open(f) as fh:
        rows += list(csv.DictReader(fh))
env = rows[0]['env']
configs = sorted(
    {(r['prior'], r['mode']) for r in rows}, key=lambda c: (['flow', 'mip', 'regression'].index(c[0]), c[1])
)
STYLE = {'stochastic': '-', 'zero': ':', 'noise0.1': '--', 'noise0.14': '--', 'noise0.5': '--'}

fig, (ax_s, ax_f, ax_l) = plt.subplots(1, 3, figsize=(15, 4))
for prior, mode in configs:
    by_step = defaultdict(list)
    for r in rows:
        if (r['prior'], r['mode']) == (prior, mode):
            by_step[int(r['step'])].append(r)
    steps = np.array(sorted(by_step)) / 1e6
    label = f'{prior} ({mode})' if mode != 'stochastic' else f'{prior} (as trained)'
    kw = {'color': COLORS[prior], 'ls': STYLE.get(mode, '-.'), 'lw': 2}
    ax_s.plot(
        steps,
        [np.mean([float(r['success']) for r in by_step[s]]) for s in sorted(by_step)],
        marker='o',
        ms=4,
        label=label,
        **kw,
    )
    for key, ax in [('stuck_frac_w', ax_f), ('longest_stuck_w', ax_l)]:
        for ok, mfc in [(0.0, COLORS[prior]), (1.0, 'white')]:
            ys = [
                np.mean([float(r[key]) for r in by_step[s] if float(r['success']) == ok])
                if any(float(r['success']) == ok for r in by_step[s])
                else np.nan
                for s in sorted(by_step)
            ]
            ax.plot(
                steps,
                ys,
                marker='o',
                ms=5,
                mfc=mfc,
                mew=1.5,
                label=f'{label}, {"failed" if ok == 0 else "succeeded"}',
                **kw,
            )
ax_s.set(title='success rate', ylim=(-0.02, 1.02))
ax_f.set(title='stalled fraction of steps, 20-step window (filled = failed, hollow = succeeded)')
ax_l.set(title='longest stall (steps)')
for ax in (ax_s, ax_f, ax_l):
    ax.set_xlabel('steps (M)')
    ax.grid(alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)
ax_s.legend(frameon=False, fontsize=7)
fig.suptitle(f'{env.replace("-singletask-v0", "")}: does the one-step policy stall in closed loop?')
fig.tight_layout()
fig.savefig(args.out, dpi=150)
print('wrote', args.out)
