"""Table and figures of figure_cv_vs_ice_subset.py: GSI, ICE with all the variables, ICE with k predictors, and R's mice with a subset (distance only:
the times of R and Python are not comparable). A run of mice with infinite values has no distance and is left out of the mean.
Run from the repository root:  .venv311_sklearn191/bin/python figure_cv_vs_ice_subset_plot.py <out_dir>
"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(sys.argv[1])
runs = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob('*/results.csv'))])
k = runs.k.iloc[0]
runs['time_gsi'] = runs.time_cv + runs.time_final
r = pd.read_csv('results/experiment_mice_R/results.csv')               # made by mice_subset.R and mice_subset_data.py
K_R = {'kf': 5, 'ud': 20}                                             # variables per regression in mice
r = r[(r.method == 'norm.nob') & (r.k == r.regime.map(K_R))].rename(columns={'excess': 'excess_mice'})
runs = runs.merge(r[['regime', 'p', 'd', 'rep', 'excess_mice']], on=['regime', 'p', 'd', 'rep'], how='left', validate='1:1')
for m in ['gsi', 'ice', 'subset']:
    runs[f'excess_{m}'] = runs[f'ed_{m}'] - runs.ed_complete          # 0 = as close to the held-out rows as the complete data
runs['subset_minus_gsi'] = runs.ed_subset - runs.ed_gsi               # paired: same data, mask and held-out rows; > 0: GSI closer
runs['gsi_closer'] = runs.subset_minus_gsi > 0
columns = ['excess_gsi', 'excess_ice', 'excess_subset', 'excess_mice', 'subset_minus_gsi', 'time_gsi', 'time_final', 'time_ice', 'time_subset']
table = runs.groupby(['regime', 'p', 'd'])[columns].agg(['mean', 'sem'])
table['gsi_closer'] = runs.groupby(['regime', 'p', 'd']).gsi_closer.sum()
table.to_csv(OUT / 'summary.csv')
print(table.round(4).to_string())

for regime, name, size in [('kf', 'GSI-KF', '$n = 50$'), ('ud', 'GSI-UD', '$n = 2d$')]:
    part = runs[runs.regime == regime]
    times = [('time_gsi', f'{name}, cross-validation + final run', 'o', '-', 'blue'), ('time_final', f'{name}, final run only', 'o', ':', 'blue'),
             ('time_ice', 'ice, all the predictors', '*', '-', 'green'), ('time_subset', f'ice, {k} predictors', 's', '-', 'red')]
    distances = [('excess_gsi', None, 'o', '-', 'blue'), ('excess_ice', None, '*', '-', 'green'), ('excess_subset', None, 's', '-', 'red'),
                 ('excess_mice', f'R package mice, {K_R[regime]} predictors (distance only)', '^', '--', 'black')]
    fig, axes = plt.subplots(2, 2, figsize=(17, 13), sharex=True, sharey='row')
    for col, p in enumerate(sorted(part.p.unique())):
        by_d = part[part.p == p].groupby('d')
        for ax, lines in [(axes[0, col], times), (axes[1, col], distances)]:
            for key, label, marker, style, color in lines:
                mean, std = by_d[key].mean(), by_d[key].std()         # mean and shaded band of one std, as in the other figures
                ax.plot(mean.index, mean, label=label, marker=marker, markersize=12, linewidth=2.5, linestyle=style, color=color)
                ax.fill_between(mean.index, mean - std, mean + std, alpha=0.2, color=color, linewidth=0)
            ax.set_xticks(mean.index)
            ax.tick_params(axis='both', labelsize=22)
            ax.grid(linewidth=0.6)
        axes[0, col].set_title(f'{size}, {p:.0%} missing', fontsize=26)
        axes[1, col].axhline(0, color='black', linewidth=1.5)         # the complete data
        axes[1, col].set_xlabel('dimension $d$', fontsize=26)
    axes[0, 0].set_ylabel('time (s)', fontsize=26)
    axes[1, 0].set_ylabel('energy distance:\nimputed $-$ complete data', fontsize=26)
    handles, labels = [a + b for a, b in zip(axes[0, 0].get_legend_handles_labels(), axes[1, 0].get_legend_handles_labels())]
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=21, frameon=False)
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    for extension in ['pdf', 'png']:
        fig.savefig(OUT / f'figure_subset_{regime}.{extension}', dpi=110, bbox_inches='tight')
