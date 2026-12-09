"""Report figure: success vs deployed spread for MIP, stochastic MIP, spread-matched MIP and flow (one panel per env).

    python analysis/plot_report_spread.py --out report/figs/spread_matched.pdf

Same data as the poster's "Giving a deterministic prior flow's spread" panels, plus puzzle-4x4 task1. x = the one-step
policy's measured spread (std across z after clipping, end of training); y = mean of the last 3 evals over 3 seeds.
Numbers are copied from EXPERIMENTS.md (midway, pointmaze alpha3, smip, nmip*, puzzle rows); stochastic MIP was not
run on puzzle.
"""

import argparse

import matplotlib.pyplot as plt

PANELS = [  # title, spread-matched MIP line (sigma = 0 first), stochastic MIP point, flow point
    ('pointmaze-medium', [(0.005, 0.82), (0.39, 1.00)], (0.11, 0.93), (0.475, 1.00)),
    ('pointmaze-large', [(0.004, 0.06), (0.41, 0.12)], (0.10, 0.05), (0.50, 0.15)),
    ('puzzle-4x4 task 1', [(0.003, 0.13), (0.056, 0.24)], None, (0.066, 0.32)),
    ('scene', [(0.003, 0.43), (0.051, 0.56), (0.085, 0.68), (0.128, 0.63)], (0.038, 0.58), (0.060, 0.77)),
    ('antmaze-large', [(0.007, 0.90), (0.109, 0.86), (0.138, 0.76)], (0.072, 0.90), (0.138, 0.74)),
]

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
args = p.parse_args()

fig, axes = plt.subplots(1, len(PANELS), figsize=(9, 1.9))
for ax, (title, line, smip, flow) in zip(axes, PANELS):
    ax.plot(*zip(*line), color='#c41230', marker='o', ms=3.5, lw=1.5, label='MIP, then spread-matched')
    if smip:
        ax.plot(*smip, ls='none', marker='D', ms=4, color='0.45', label='stochastic MIP')
    ax.axhline(flow[1], color='#2a78d6', ls='--', lw=1)
    ax.plot(*flow, ls='none', marker='*', ms=8, color='#2a78d6', label='flow')
    ax.set_title(title, fontsize=8)
    ax.set_xlabel('deployed spread', fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].set_ylabel('success (last 3 evals)', fontsize=7)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=7)
fig.tight_layout(w_pad=0.8)
fig.savefig(args.out, bbox_inches='tight')
print('wrote', args.out)
