"""Scores of R's mice, table and figure for figure_subset_factors.py (synthetic, factors) and real_data_subset.py (real).
Run from the repository root:  .venv311_sklearn191/bin/python figure_subset_fail_plot.py <factors|real>
Reads run_*.npz, finer_*.npz, top_*.npz and the out_norm.nob_k<k>_*.csv of mice_subset.R, writes results.csv (one line per imputed data set), summary.csv and the figure.
excess = energy distance to the held-out rows minus that of the complete data; share = excess / excess of 'alone' (every column drawn alone):
0 = as good as the complete data, 1 = the other variables were not used at all. With many factors a large part of it comes from the column means, which are
estimated on few rows, and not from the predictors: compare 'kept' first.
kept = slope of the correlations of the imputed data on the true ones (of the held-out rows for real data): 1 = kept, (1 - p)^2 = no predictor was used
(0.56 for 25% missing: the pairs of entries that are both seen). The known harm of a subset is that the correlations with the variables left out shrink. rmse is saved but not drawn: it does not rank draws fairly.
Synthetic data: the true law is known, so every distance is computed again with 20000 new held-out rows (the saved runs used 1000).
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import real_data_subset as real

KIND = sys.argv[1]
OUT, KEY, X_AXIS = (Path('results/experiment_subset_factors'), 'regime', 'r') if KIND == 'factors' else (Path('results/experiment_subset_real'), 'data', 'p')
features = lru_cache(real.features)


def distance(A, held):                                                      # up to a constant: the held-out rows against themselves cancel in the excess
    cross = sum(np.sqrt(np.maximum((A ** 2).sum(1)[:, None] + (b ** 2).sum(1) - 2 * A @ b.T, 0)).sum() for b in np.array_split(held, 10))
    return 1000 * (2 * cross / (len(A) * len(held)) - real.real.within(A))  # matrix product in blocks: much faster than cdist


def kept(Z, C):                                                             # C: true correlation matrix; the diagonal is left out
    pairs = np.triu_indices(len(C), 1)
    return np.corrcoef(Z.T)[pairs] @ C[pairs] / (C[pairs] @ C[pairs])


def score(file):
    z, name = np.load(file), file.stem[4:]
    row = json.loads(str(z['row']))
    if KIND == 'factors':
        fine, top = file.with_name(f'finer_{name}.npz'), file.with_name(f'top_{name}.npz')
        if not (fine.exists() and top.exists()):
            print('not finished yet:', name)
            return None
        X, M, Zs = z['X'], z['M'] == 1, {m: z[m] for m in ['ice', 'subset', 'exact', 'alone']}
        Zs = dict(gsi=np.load(fine)['gsi'], **Zs, top=np.load(top)['top'], gsicoarse=z['gsi'])      # gsi: refined lambda, gsicoarse: first grid
        row['lambda_over_n_coarse'], row['lambda_over_n'] = row['lambda_over_n'], float(np.load(fine)['lambda_over_n'])
        rng = np.random.default_rng([2027, row['r'], row['rep'], row['d']])
        held = rng.standard_normal((20000, row['d'])) @ np.linalg.cholesky(z['C']).T
        C, complete = z['C'], distance(X, held)
        row.update({f'excess_{m}': distance(z_m, held) - complete for m, z_m in Zs.items()}, kept_complete=kept(X, C),
                   **{f'kept_{m}': kept(z_m, C) for m, z_m in Zs.items()}, **{f'rmse_{m}': np.sqrt(((z_m - X)[M] ** 2).mean()) for m, z_m in Zs.items()})
    else:
        F = features(row['data'])
        X, M, held = (F[z['train']] - z['mean']) / z['std'], z['M'] == 1, (F[z['test']] - z['mean']) / z['std']
        C, complete = np.corrcoef(held.T), distance(X, held)
        row['kept_complete'] = kept(X, C)
        for m in ['gsi', 'ice', 'subset', 'alone']:
            Z = X.copy()
            Z[M] = z[m]
            row[f'excess_{m}'], row[f'kept_{m}'] = 1000 * (row[f'ed_{m}'] - row['ed_complete']), kept(Z, C)
    for f in sorted(OUT.glob(f'out_norm.nob_k*_{name}.csv')):
        k, Z = f.name.split('_k')[1].split('_')[0], pd.read_csv(f, header=None).to_numpy(float)
        assert np.abs(Z - X)[~M].max() < 1e-9                               # the seen entries are untouched
        if not np.isfinite(Z).all():                                        # no distance: counted as a failure below
            row[f'excess_mice{k}'] = np.nan
        else:
            row[f'excess_mice{k}'] = distance(Z, held) - complete
        row[f'rmse_mice{k}'], row[f'largest_mice{k}'] = np.sqrt(((Z - X)[M] ** 2).mean()), np.abs(Z).max()
        row[f'kept_mice{k}'] = kept(Z, C) if np.isfinite(Z).all() else np.nan
    return row


with ThreadPoolExecutor(4) as pool:                                         # four data sets at a time (numpy releases the lock)
    runs = pd.DataFrame([row for row in pool.map(score, sorted(OUT.glob('run_*.npz'))) if row])
methods = [c[7:] for c in runs.columns if c.startswith('excess_')]
for m in methods:
    runs[f'share_{m}'] = runs[f'excess_{m}'] / runs.excess_alone
runs.to_csv(OUT / 'results.csv', index=False)
groups = runs.groupby([KEY, X_AXIS])
for what in ['excess', 'share', 'kept', 'rmse']:
    print(f'\n{what}, mean over the repetitions'); print(groups[[f'{what}_{m}' for m in (['complete'] if what == 'kept' else []) + methods]].mean().round(3).to_string())
print('\nlambda / n chosen, times'); print(runs.groupby([KEY, X_AXIS]).lambda_over_n.apply(lambda s: s.round(3).value_counts().to_dict()).to_string())
print('\npaired: excess of the subset minus excess of GSI, mean +- standard error, GSI closer in x of n')
paired = {}
for m in [m for m in methods if m not in ('gsi', 'exact', 'alone')]:
    diff = runs[f'excess_{m}'] - runs.excess_gsi
    g = diff.groupby([runs[KEY], runs[X_AXIS]])
    paired[m] = g.mean().round(2).astype(str) + ' +- ' + g.sem().round(2).astype(str) + '  ' + g.apply(lambda s: f'{(s > 0).sum()}/{s.notna().sum()}')
print(pd.DataFrame(paired).to_string())
groups[[c for c in runs.columns if c.split('_')[0] in ('excess', 'share', 'kept', 'rmse')]].agg(['mean', 'std', 'count']).to_csv(OUT / 'summary.csv')

TITLES = {'kf': '$n = 50$, $d = 300$', 'ud': '$n = 400$, $d = 200$', 'superconductivity': 'Superconductivity, $d = 81$', 'musk': 'Musk, $d = 166$'}
mice = sorted((m for m in methods if m.startswith('mice')), key=lambda m: int(m[4:]))
columns = [c for c in TITLES if c in set(runs[KEY])]
panels = [('share', 'energy distance\n(0: complete data, 1: no predictors)', 0), ('kept', 'share of the correlations kept\n(1: all, 0.56: no predictors)', 1)]
if KIND == 'real':                                                                              # the correlations are kept by every method (summary.csv)
    panels = [('excess', 'energy distance:\nimputed $-$ complete data ($\\times 10^{-3}$)', 0)]
height = 6 * len(panels) + 2.2
fig, axes = plt.subplots(len(panels), len(columns), figsize=(8.5 * len(columns) + 1.5 * (len(columns) == 1), height), sharex='col', squeeze=False)
for col, name in enumerate(columns):
    part = runs[runs[KEY] == name]
    usable = [m for m in mice if part[f'excess_{m}'].notna().any()]
    best = min(usable, key=lambda m: part[f'excess_{m}'].mean()) if usable else None           # in favour of mice: its better number of variables
    lines = [('gsi', 'GSI, all the variables', 'o', '-', 'blue'), ('ice', 'ice, all the variables', '*', '-', 'green'), ('subset', 'ice, 20 variables drawn at random', 's', '-', 'red')]
    lines += [('top', 'ice, 20 most correlated variables', 'D', '--', 'red')] if KIND == 'factors' else []
    lines += [(best, 'R package mice, most correlated variables', '^', '--', 'black')] if best else []
    lines += [('exact', 'draws from the true law', None, ':', 'gray')] if KIND == 'factors' else []
    ticks = sorted(part[X_AXIS].unique())
    for ax, (what, ylabel, complete) in zip(axes[:, col], panels):
        for m, label, marker, style, color in lines:
            g = part.groupby(X_AXIS)[f'{what}_{m}']
            ax.plot(range(len(ticks)), g.mean(), label=label, marker=marker, markersize=12, linewidth=2.5, linestyle=style, color=color)
            ax.fill_between(range(len(ticks)), g.mean() - g.std(), g.mean() + g.std(), alpha=0.2, color=color, linewidth=0)
        ax.set_xticks(range(len(ticks)), ticks if KIND == 'factors' else [f'{t:.0%}' for t in ticks])
        ax.axhline(complete, color='black', linewidth=1.5)                                      # the complete data
        if col == 0:
            ax.set_ylabel(ylabel, fontsize=24)
        ax.tick_params(axis='both', labelsize=22)
        ax.grid(linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0, col].set_title(TITLES[name] + (f' (mice: {best[4:]})' if best else ''), fontsize=26)
    axes[-1, col].set_xlabel('number of factors $r$' if KIND == 'factors' else 'missing entries', fontsize=26)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncol=2 if len(columns) > 1 else 1, fontsize=21, frameon=False)
fig.align_ylabels(axes[:, 0])
fig.tight_layout(rect=(0, (1.5 if len(columns) > 1 else 2.0) / height, 1, 1))
for extension in ['pdf', 'png']:
    fig.savefig(OUT / f'figure_subset_{KIND}.{extension}', dpi=110, bbox_inches='tight')
