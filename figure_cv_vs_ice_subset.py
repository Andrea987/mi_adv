"""MICE with a subset of the variables on the saved data sets of the cross-validation figures.

ICE = IterativeImputer(BayesianRidge, sample_posterior=True) as in figure_cv_vs_ice_bayesian_ridge.py, but every regression uses only
k predictors (n_nearest_features = k): drawn at random with probability proportional to |correlation|, and redrawn at every iteration.
Data, mask, held-out rows, seed and number of sweeps are those of the saved runs, so GSI and ICE with all the variables are not rerun.

Run from the repository root:  .venv311_sklearn191/bin/python figure_cv_vs_ice_subset.py <setting, e.g. kf_p0.6> <k> <out_dir>
Runs already in out_dir are skipped. The imputations do not depend on the load of the computer, the times do.
"""
import json, os, shutil, sys, time
from pathlib import Path
import figure_cv_vs_ice_bayesian_ridge as cv          # one thread, ICE settings, energy distance
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge

SAVED = Path('results/experiment_cv_vs_ice_br')


def run_subset(X_obs, seed, k):
    t0, c0, _ = cv.clocks()
    Z = IterativeImputer(estimator=BayesianRidge(), random_state=seed, n_nearest_features=k, **cv.ICE).fit_transform(X_obs)
    t1, c1, memory = cv.clocks()
    return Z, t1 - t0, c1 - c0, memory


def main(setting, k, out):
    (out / setting).mkdir(parents=True, exist_ok=True)
    for f in [__file__, cv.__file__]:
        shutil.copy(f, out)
    files = sorted((SAVED / setting).glob('run_d*_rep*.npz'), key=lambda f: int(f.stem.split('_d')[1].split('_')[0]))
    for file in files:
        if (out / setting / file.name).exists():
            continue
        z = np.load(file)
        X, M, H, row = z['X'], z['M'], z['H'], json.loads(str(z['row']))
        d, seed = row['d'], cv.SEED + 1000 * row['rep'] + row['d']             # the seed of ICE in the saved run
        load = os.getloadavg()[0]
        Z, wall, cpu, memory = cv.alone(run_subset, np.where(M == 1, np.nan, X), seed, k if k < d - 1 else None)
        if k >= d - 1:                                                         # all the predictors: must be the saved ICE
            print(f'{setting} {file.stem}: largest difference with the saved ICE {np.abs(Z - z["ice"]).max():.1e}', flush=True)
        ed = cv.energy_distance(Z, H, cdist(H, H).sum() / (len(H) * (len(H) - 1)))
        row = {c: row[c] for c in ['regime', 'p', 'd', 'n', 'rep', 'ed_complete', 'ed_gsi', 'ed_ice', 'time_cv', 'time_final', 'time_ice']}
        row.update(k=k, ed_subset=ed, time_subset=wall, cpu_subset=cpu, memory_subset=memory, load_subset=load,
                   rmse_subset=np.sqrt(((Z - X)[M == 1] ** 2).mean()), rmse_gsi=np.sqrt(((z['gsi'] - X)[M == 1] ** 2).mean()),
                   rmse_ice=np.sqrt(((z['ice'] - X)[M == 1] ** 2).mean()), date=time.strftime('%Y-%m-%d %H:%M:%S'))
        np.savez_compressed(out / setting / file.name, subset=Z, row=json.dumps(row))
        csv = out / setting / 'results.csv'
        pd.DataFrame([row]).to_csv(csv, mode='a', header=not csv.exists(), index=False)
        print(f"{setting} rep {row['rep']} d={d}: distance - complete: subset {ed - row['ed_complete']:.4f} GSI {row['ed_gsi'] - row['ed_complete']:.4f} "
              f"ICE {row['ed_ice'] - row['ed_complete']:.4f} | subset {wall:.2f} s (load {load:.0f})", flush=True)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
