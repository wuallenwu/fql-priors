"""Training diagnostics per prior from the existing train.csv / eval.csv logs (no new runs needed).

    python analysis/plot_diag.py midway scene-play-singletask-v0 antmaze-large-navigate-singletask-v0

Writes results/<group>/<env>_diag.png (mean +- std over seeds) and prints a table at selected steps.
Panels: eval success; critic Q on dataset actions; Q(one-step action) - Q(dataset action), i.e. how much
the policy's action is valued above the data by its own critic; critic TD loss; one-step policy MSE to
held-out dataset actions; distillation loss (one-step vs. prior output).
"""

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from plot_eval import COLORS, PRIORS, read_csv

PANELS = [  # (title, csv columns -> value)
    ('eval success', 'eval', ['step', 'evaluation/success'], lambda c: c[1]),
    ('critic Q on dataset actions (train)', 'train', ['step', 'training/critic/q_mean'], lambda c: c[1]),
    ('Q(one-step) - Q(data) (train)', 'train', ['step', 'training/actor/q', 'training/critic/q_mean'], lambda c: c[1] - c[2]),
    ('critic TD loss (train)', 'train', ['step', 'training/critic/critic_loss'], lambda c: c[1]),
    ('one-step MSE to dataset actions (val)', 'train', ['step', 'validation/actor/mse'], lambda c: c[1]),
    ('distill loss: one-step vs prior (train)', 'train', ['step', 'training/actor/distill_loss'], lambda c: c[1]),
]  # fmt: skip
TABLE_STEPS = [300000, 1000000]


def series(dirpath, kind, cols, f):
    rows = read_csv(f'{dirpath}/{"eval" if kind == "eval" else "train"}.csv', cols)
    return np.array([r[0] for r in rows]), np.array([f(r) for r in rows])


def main(group, envs):
    dirs = {}  # (env, prior) -> run dirs
    for dirpath, _, files in os.walk(f'results/{group}'):
        if 'flags.json' in files and 'train.csv' in files and 'eval.csv' in files:
            with open(f'{dirpath}/flags.json') as f:
                flags = json.load(f)
            dirs.setdefault((flags['env_name'], flags['agent']['prior']), []).append(dirpath)

    for env in envs:
        fig, axes = plt.subplots(2, 3, figsize=(14, 7))
        table = {}
        for ax, (title, kind, cols, f) in zip(axes.flat, PANELS):
            for prior in PRIORS:
                ds = sorted(dirs.get((env, prior), []))
                if not ds:
                    continue
                ss = [series(d, kind, cols, f) for d in ds]
                n = min(len(s[0]) for s in ss)
                steps, ys = ss[0][0][:n], np.stack([y[:n] for _, y in ss])
                mu, sd = ys.mean(0), ys.std(0)
                ax.plot(steps / 1e6, mu, color=COLORS[prior], lw=2, label=f'{prior} (n={len(ds)})')
                ax.fill_between(steps / 1e6, mu - sd, mu + sd, color=COLORS[prior], alpha=0.15, lw=0)
                for t in TABLE_STEPS:
                    i = int(np.argmin(np.abs(steps - t)))
                    table[(title, prior, t)] = (mu[i], sd[i])
            ax.set(title=title, xlabel='steps (M)')
            if 'loss' in title or 'MSE' in title:
                ax.set_yscale('log')
            ax.grid(alpha=0.25)
            ax.spines[['top', 'right']].set_visible(False)
        axes.flat[0].legend(frameon=False, fontsize=8)
        fig.suptitle(f'{env}: training diagnostics per prior (mean +- std over seeds)')
        fig.tight_layout()
        out = f'results/{group}/{env}_diag.png'
        fig.savefig(out, dpi=150)
        print('wrote', out)

        print(f'\n{env}')
        print(f'{"metric":42s} {"prior":11s} ' + ' '.join(f'{t // 1000:>7d}k' for t in TABLE_STEPS))
        for title, *_ in PANELS:
            for prior in PRIORS:
                if (title, prior, TABLE_STEPS[0]) not in table:
                    continue
                vals = ' '.join(f'{table[(title, prior, t)][0]:8.3f}' for t in TABLE_STEPS)
                print(f'{title:42s} {prior:11s} {vals}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
