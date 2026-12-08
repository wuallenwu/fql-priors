"""Where failed episodes stall on pointmaze-large, one maze panel per prior (test 3b; slide figure).

Each dot is the start of the longest windowed stall in one failed episode (stall_obs column of stuck.py CSVs,
3 seeds x 5 checkpoints x 20 episodes). No success rates in the titles: these average over checkpoints 200k-1M and
would not match the poster's last-3 numbers.

    python analysis/plot_stall_sites.py --panels 'results/followups/sites_pml_mip.csv:MIP' \
        'results/followups/sites_pml_flow.csv:flow:stochastic' --out poster/figs/stall_sites.pdf
"""

import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np

# ogbench locomaze 'large' maze_map (1 = wall); cell (i, j) is centered at x = 4j - 4, y = 4i - 4, 4 units wide.
MAZE = np.array(
    [
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1],
        [1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
        [1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1],
        [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1],
        [1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1],
        [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ]
)
START, GOAL = (1, 1), (7, 10)  # default task (task1)

p = argparse.ArgumentParser()
p.add_argument('--panels', nargs='+', required=True, help='csv:label[:mode] (mode defaults to stochastic)')
p.add_argument('--out', required=True)
args = p.parse_args()


def xy(ij):
    return 4 * ij[1] - 4, 4 * ij[0] - 4


fig, axes = plt.subplots(1, len(args.panels), figsize=(2.0 * len(args.panels), 1.55))
for ax, panel in zip(axes, args.panels):
    path, label, *mode = panel.split(':')
    mode = mode[0] if mode else 'stochastic'
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r['mode'] == mode]
    stalls = np.array(
        [[float(v) for v in r['stall_obs'].split()] for r in rows if r['success'] == '0.0' and r['stall_obs']]
    )
    for i, j in zip(*np.nonzero(MAZE)):
        x, y = xy((i, j))
        ax.add_patch(plt.Rectangle((x - 2, y - 2), 4, 4, color='0.82', lw=0))
    ax.scatter(stalls[:, 0], stalls[:, 1], s=4, alpha=0.35, color='#C41230', lw=0)
    for ij, name, dy in [(START, 'start', 3.1), (GOAL, 'goal', 0)]:
        ax.text(xy(ij)[0], xy(ij)[1] - dy * 1.15, name, ha='center', va='center', fontsize=7, color='0.2')
    ax.set_title(label, fontsize=9)
    ax.set(xlim=(-6, 42), ylim=(-6, 30), aspect='equal', xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(False)
fig.tight_layout()
fig.savefig(args.out, bbox_inches='tight')
print(f'wrote {args.out}')
