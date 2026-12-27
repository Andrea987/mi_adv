"""Data for mice_subset.R, and energy distances of its results.
python mice_subset_data.py export <folder>      writes in_*.csv (missing = NA) from the saved runs of results/experiment_cv_vs_ice_br
python mice_subset_data.py score <folder>       reads times.csv and out_*.csv, writes results.csv (one line per imputed data set)
"""
import json, sys
from pathlib import Path
import figure_cv_vs_ice_bayesian_ridge as cv
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

SAVED, SETTINGS = Path('results/experiment_cv_vs_ice_br'), ['kf_p0.6', 'kf_p0.25', 'ud_p0.05', 'ud_p0.25']
action, folder = sys.argv[1], Path(sys.argv[2])
if action == 'export':
    folder.mkdir(parents=True, exist_ok=True)
    for s in SETTINGS:
        for f in (SAVED / s).glob('run_d*_rep*.npz'):
            z = np.load(f)
            pd.DataFrame(np.where(z['M'] == 1, np.nan, z['X'])).to_csv(folder / f'in_{s}_{f.stem[4:]}.csv', header=False, index=False, na_rep='NA', float_format='%.17g')
else:
    rows = []
    names = ['run', 'k', 'method', 'sweeps', 'time', 'cpu', 'logged_events', 'left_missing']
    for t in pd.read_csv(folder / 'times.csv', names=names).drop_duplicates(['run', 'k', 'method'], keep='last').itertuples(index=False):
        s, stem = t.run.rsplit('_d', 1)
        z = np.load(SAVED / s / f'run_d{stem}.npz')
        X, M, H, row = z['X'], z['M'], z['H'], json.loads(str(z['row']))
        Z = pd.read_csv(folder / f'out_{t.method}_k{t.k}_{t.run}.csv', header=None).to_numpy(float)
        assert np.abs(Z - X)[M == 0].max() < 1e-9                          # the seen entries are untouched
        ed = cv.energy_distance(Z, H, cdist(H, H).sum() / (len(H) * (len(H) - 1)))
        rows.append(dict(regime=row['regime'], p=row['p'], d=row['d'], n=row['n'], rep=row['rep'], **t._asdict(), excess=ed - row['ed_complete'],
                         excess_gsi=row['ed_gsi'] - row['ed_complete'], excess_ice=row['ed_ice'] - row['ed_complete'],
                         rmse=np.sqrt(((Z - X)[M == 1] ** 2).mean()), largest=np.abs(Z).max()))
    pd.DataFrame(rows).to_csv(folder / 'results.csv', index=False)
    print(pd.DataFrame(rows).groupby(['regime', 'p', 'd', 'method', 'k'])[['excess', 'excess_gsi', 'excess_ice', 'rmse', 'largest', 'time', 'logged_events', 'left_missing']].mean().round(4).to_string())
