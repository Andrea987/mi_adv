"""
Thesis figure on the subset of 20 variables: score = energy distance to the test set of the imputed data minus that of the complete data.
Left: Superconductivity (real_data_subset.py). Right: Gaussian data with r factors, n = 400, d = 200 (figure_subset_factors.py).
GSI-UD: lambda chosen by cross-validation among the five values printed in the thesis (excess_gsicoarse in the synthetic table).
Run from the repository root, after figure_subset_fail_plot.py:  .venv311_sklearn191/bin/python figure_subset_thesis_plot.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

OUT = Path('results/experiment_subset_thesis')
OUT.mkdir(exist_ok=True)
real = pd.read_csv('results/experiment_subset_real/results.csv')
factors = pd.read_csv('results/experiment_subset_factors/results.csv').query('regime == "ud"')

panels = [(real, 'p', 'gsi', 'superconductivity, $n = 3000$, $d = 81$', '$p_{miss}$'),
          (factors, 'r', 'gsicoarse', 'Gaussian data, $n = 400$, $d = 200$', 'number of factors $r$')]
fig, axes = plt.subplots(1, 2, figsize=(17, 8.6))
for ax, (runs, x, gsi, title, xlabel) in zip(axes, panels):
    for m, label, marker, style, color in [(gsi, 'GSI-UD, all the variables', 'o', '-', 'blue'), ('ice', 'ice, all the variables', '*', '-', 'green'),
                                           ('subset', 'ice, 20 variables drawn at random', 's', '-', 'red'),
                                           ('mice20', 'mice, 20 most correlated variables', '^', '--', 'black')]:
        by_x = runs.groupby(x)[f'excess_{m}']                  # already multiplied by 1000
        mean, std = by_x.mean(), by_x.std()                    # mean and shaded band of one std, as in the other figures
        ax.plot(mean.index, mean, label=label, marker=marker, markersize=12, linewidth=2.5, linestyle=style, color=color)
        ax.fill_between(mean.index, mean - std, mean + std, alpha=0.15, color=color, linewidth=0)
        print(x, m, mean.round(2).to_dict())
    if x == 'r':
        ax.set_xscale('log')
        ax.minorticks_off()
    ax.set_xticks(mean.index, mean.index)
    ax.axhline(0, color='black', linewidth=1.5)                # the complete data
    ax.set_ylim(bottom=-1.2)
    ax.set_title(title, fontsize=26)
    ax.set_xlabel(xlabel, fontsize=26)
    ax.tick_params(axis='both', labelsize=22)
    ax.grid(linewidth=0.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel('score ($\\times 10^{-3}$)', fontsize=26)
fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2, fontsize=21, frameon=False, handlelength=2.6, columnspacing=1.5)
fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=3)
for extension in ['pdf', 'png']:
    fig.savefig(OUT / f'figure_subset_thesis.{extension}', dpi=110, bbox_inches='tight')
