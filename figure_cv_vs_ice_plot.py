"""
Table and figures of figure_cv_vs_ice_bayesian_ridge.py: time against d, and energy distance to the held-out set, GSI against ICE.
Run from the repository root:  .venv311_sklearn191/bin/python figure_cv_vs_ice_plot.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FOLDER = Path('results/experiment_cv_vs_ice_br')

runs = pd.concat([pd.read_csv(f) for f in sorted(FOLDER.glob('*/results.csv'))])
runs['time_gsi'] = runs.time_cv + runs.time_final
runs['excess_gsi'] = runs.ed_gsi - runs.ed_complete            # how much farther from the held-out set than the complete data
runs['excess_ice'] = runs.ed_ice - runs.ed_complete
runs['gsi_minus_ice'] = runs.ed_gsi - runs.ed_ice              # paired: same data, same mask, same held-out set
# ICE without the d x d covariance matrix that scikit-learn 1.9.1 builds in every regression (same imputations): its processor cycles
# relative to GSI-KF with cross-validation, measured on repetitions 0 and 1, times the time of GSI-KF in the same repetition
cycles = pd.read_csv(FOLDER / 'cycles.csv').pivot(index=['p', 'd', 'rep'], columns='method', values='cycles')
runs = runs.merge((cycles.thin / cycles.gsi).rename('ratio').reset_index().assign(regime='kf'), how='left')
runs['time_thin'] = runs.ratio * runs.time_gsi

# mean and standard error over the repetitions
columns = ['time_gsi', 'time_final', 'time_ice', 'time_thin', 'excess_gsi', 'excess_ice', 'gsi_minus_ice']
table = runs.groupby(['regime', 'p', 'd'])[columns].agg(['mean', 'sem'])
table.to_csv(FOLDER / 'summary.csv')
print(table.round(4).to_string())

for regime, name, size, list_p, thin in [('kf', 'GSI-KF', '$n = 50$', [0.25, 0.6], False), ('kf', 'GSI-KF', '$n = 50$', [0.25, 0.6], True), ('ud', 'GSI-UD', '$n = 2d$', [0.05, 0.25], False)]:
    lines_time = [('time_gsi', f'{name}, cross-validation + final run', 'o', '-', 'blue'), ('time_final', f'{name}, final run only', 'o', ':', 'blue'),
                  ('time_ice', 'ice (scikit-learn 1.9.1)', '*', '-', 'green')]
    if thin:
        lines_time.append(('time_thin', 'ice (thin SVD)', '*', ':', 'green'))
    lines_distance = [('excess_gsi', None, 'o', '-', 'blue'), ('excess_ice', None, '*', '-', 'green')]
    fig, axes = plt.subplots(2, 2, figsize=(17, 13), sharex=True, sharey='row')
    for col, p in enumerate(list_p):
        by_d = runs[(runs.regime == regime) & (runs.p == p)].groupby('d')
        for ax, lines in [(axes[0, col], lines_time), (axes[1, col], lines_distance)]:
            for key, label, marker, style, color in lines:
                mean, std = by_d[key].mean(), by_d[key].std()  # mean and shaded band of one std, as in the other figures
                ax.plot(mean.index, mean, label=label, marker=marker, markersize=12, linewidth=2.5, linestyle=style, color=color)
                ax.fill_between(mean.index, mean - std, mean + std, alpha=0.2, color=color, linewidth=0)
            ax.set_xticks(mean.index)
            ax.tick_params(axis='both', labelsize=22)
            ax.grid(linewidth=0.6)
        axes[0, col].set_title(f'{size}, {p:.0%} missing', fontsize=26)
        axes[1, col].axhline(0, color='black', linewidth=1.5)  # the complete data
        axes[1, col].set_xlabel('dimension $d$', fontsize=26)
    axes[0, 0].set_ylabel('time (s)', fontsize=26)
    axes[1, 0].set_ylabel('energy distance:\nimputed $-$ complete data', fontsize=26)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncol=2, fontsize=21, frameon=False, handlelength=2, columnspacing=1.5)
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for extension in ['pdf', 'png']:
        fig.savefig(FOLDER / f'figure_cv_vs_ice_{regime}{"_and_ice_without_sigma" if thin else ""}.{extension}', dpi=110, bbox_inches='tight')
