"""Off-support test (Much Ado's manifold-adherence claim, for RL priors): action distance vs. state perturbation.

    python analysis/plot_perturb.py --out results/perturb/perturb.png

Reads results/perturb/perturb_<env>_std<s>.csv (analysis/action_support.py --perturb_std s, 1M checkpoints).
Left panels: distance of the prior's samples to the nearest dataset action at the k nearest training states,
vs. perturbation std (per-dim, standardized obs). Right panels: same for the one-step policy. Lines = mean over
seeds, bands = std over seeds. Much Ado predicts the iterative (flow) prior's distance grows most slowly.
"""

import argparse
import csv
import glob
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from plot_eval import COLORS, PRIORS

p = argparse.ArgumentParser()
p.add_argument('--dir', default='results/perturb')
p.add_argument('--out', required=True)
args = p.parse_args()

rows = []
for f in glob.glob(f'{args.dir}/perturb_*_std*.csv'):
    with open(f) as fh:
        rows += list(csv.DictReader(fh))
envs = sorted({r['env'] for r in rows})

fig, axes = plt.subplots(len(envs), 2, figsize=(10, 3.6 * len(envs)), squeeze=False)
for (ax_p, ax_o), env in zip(axes, envs):
    for ax, key, title in [(ax_p, 'prior_dist', 'prior samples'), (ax_o, 'onestep_dist', 'one-step policy')]:
        for prior in PRIORS:
            by = defaultdict(list)  # std -> per-seed values
            for r in rows:
                if r['env'] == env and r['prior'] == prior:
                    by[float(r['perturb_std'])].append(float(r[key]))
            stds = sorted(by)
            mu = np.array([np.mean(by[s]) for s in stds])
            sd = np.array([np.std(by[s]) for s in stds])
            ax.plot(stds, mu, color=COLORS[prior], marker='o', ms=4, lw=2, label=f'{prior} (n={len(by[stds[0]])})')
            ax.fill_between(stds, mu - sd, mu + sd, color=COLORS[prior], alpha=0.15, lw=0)
        ax.set(title=f'{env.replace("-singletask-v0", "")}: {title}', xlabel='state perturbation (per-dim std)')
        ax.grid(alpha=0.25)
        ax.spines[['top', 'right']].set_visible(False)
    ax_p.set_ylabel('distance to nearby dataset actions')
    ax_p.legend(frameon=False, fontsize=8)
fig.suptitle('Off-support states: action distance to the data vs. perturbation (1M checkpoints)')
fig.tight_layout()
fig.savefig(args.out, dpi=150)
print('wrote', args.out)
