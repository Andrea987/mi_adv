"""
Figure of superconductivity_heldout_experiment.py, in the style of figure_cv_vs_ice_plot.py.
Run from the repository root:  .venv311_sklearn191/bin/python superconductivity_heldout_plot.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

FOLDER = Path('results/superconductivity_n3000')

runs = pd.read_csv(FOLDER / 'results.csv')
runs['excess_gsi'] = 1e3 * (runs.ed_gsi - runs.ed_complete)    # how much farther from the test rows than the complete data
runs['excess_ice'] = 1e3 * (runs.ed_ice - runs.ed_complete)
runs['gsi_minus_ice'] = 1e3 * (runs.ed_gsi - runs.ed_ice)      # paired: same split, same mask
by_p = runs.groupby('p')

fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))
for key, label, marker, color in [('excess_gsi', 'GSI-UD', 'o', 'blue'), ('excess_ice', 'ice', '*', 'green')]:
    mean, std = by_p[key].mean(), by_p[key].std()              # mean and shaded band of one std, as in the other figures
    axes[0].plot(mean.index, mean, label=label, marker=marker, markersize=12, linewidth=2.5, color=color)
    axes[0].fill_between(mean.index, mean - std, mean + std, alpha=0.2, color=color, linewidth=0)
for p, x in by_p.gsi_minus_ice:                                # one point per split, mean and 95% interval (paired t)
    shift = np.linspace(-0.018, 0.018, len(x))
    half = stats.t.ppf(0.975, len(x) - 1) * x.sem()
    axes[1].plot(p - 0.03 + shift, x, 'o', color='gray', markersize=8, alpha=0.6, label='one split' if p == 0.1 else None)
    axes[1].errorbar(p + 0.03, x.mean(), yerr=half, fmt='s', color='black', markersize=11, linewidth=2.5, capsize=8,
                     label='mean and 95% interval' if p == 0.1 else None)
for ax, title, ylabel in [(axes[0], 'distance to the test set', 'energy distance:\nimputed $-$ complete data ($\\times 10^{-3}$)'),
                          (axes[1], 'difference on the same split', 'GSI-UD $-$ ice ($\\times 10^{-3}$)')]:
    ax.axhline(0, color='black', linewidth=1.5)
    ax.set_title(title, fontsize=26)
    ax.set_xlabel('$p_{miss}$', fontsize=26)
    ax.set_ylabel(ylabel, fontsize=26)
    ax.set_xticks(sorted(runs.p.unique()))
    ax.tick_params(axis='both', labelsize=22)
    ax.grid(linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', fontsize=21)
fig.tight_layout(w_pad=4)
for extension in ['pdf', 'png']:
    fig.savefig(FOLDER / f'figure_superconductivity.{extension}', dpi=110, bbox_inches='tight')
print(by_p[['excess_gsi', 'excess_ice', 'gsi_minus_ice']].agg(['mean', 'std']).round(3).to_string())
