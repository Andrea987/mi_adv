"""When are 20 variables not enough? GSI, ICE with all the variables and ICE with 20 variables on Gaussian data with
    C(r) = 0.75 U U' + 0.25 I,    rows of U = random unit vectors of R^r (new U in every repetition).
75% of the variance of every variable comes from the r common factors, whatever r. r = 1: all the correlations are +-0.75, as in the data of
figure_cv_vs_ice_bayesian_ridge.py. Large r: many small correlations, the information is spread over many variables.
Same code, sweeps, grid of lambda and distance as figure_cv_vs_ice_bayesian_ridge.py. 25% missing; kf: n = 50, d = 300; ud: n = 400, d = 200.
The figure (figure_subset_fail_plot.py) uses the finer lambda of figure_subset_factors_lambda.py for GSI and 20000 new held-out rows.
References: exact = missing entries drawn from their true conditional law; alone = every column drawn alone (mean and std of its seen entries).

Run from the repository root:  .venv311_sklearn191/bin/python figure_subset_factors.py <kf|ud> <repetition> <out_dir>
Finished runs are skipped. The imputations do not depend on the load of the computer, the times do. in_*.csv are the same data for mice_subset.R.
"""
import json, os, shutil, sys
from pathlib import Path
import figure_cv_vs_ice_bayesian_ridge as cv          # one thread; GSI with cross-validation, ICE, energy distance
import numpy as np
import pandas as pd
from figure_cv_vs_ice_subset import run_subset        # ICE with k predictors, drawn with probability proportional to |correlation|
from scipy.spatial.distance import cdist

SHARED, P, SUBSET, LIST_R = 0.75, 0.25, 20, [1, 5, 10, 20, 50]
SIZE = {'kf': (50, 300), 'ud': (400, 200)}            # n, d


def covariance(d, r, rng):
    U = rng.standard_normal((d, r))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    return SHARED * U @ U.T + (1 - SHARED) * np.eye(d)


def exact_draw(X, M, C, rng):
    Z = X.copy()
    for i in range(len(X)):
        m, o = M[i] == 1, M[i] == 0
        B = np.linalg.solve(C[np.ix_(o, o)], C[np.ix_(o, m)]).T
        Z[i, m] = B @ X[i, o] + np.linalg.cholesky(C[np.ix_(m, m)] - B @ C[np.ix_(o, m)]) @ rng.standard_normal(m.sum())
    return Z


def main(regime, rep, out):
    out.mkdir(parents=True, exist_ok=True)
    for f in [__file__, 'figure_cv_vs_ice_subset.py', *cv.CODE]:
        shutil.copy(f, out)
    n, d = SIZE[regime]
    for r in LIST_R:
        name, seed = f'{regime}_r{r}_rep{rep}', [cv.SEED, r, rep, d]
        if (out / f'run_{name}.npz').exists():
            continue
        rng = np.random.default_rng(seed)
        C = covariance(d, r, rng)
        L = np.linalg.cholesky(C)
        X, H = rng.standard_normal((n, d)) @ L.T, rng.standard_normal((cv.N_HELD, d)) @ L.T
        M, fold = rng.binomial(1, P, size=(n, d)), rng.permutation(n) % cv.K
        X_obs = np.where(M == 1, np.nan, X)
        pd.DataFrame(X_obs).to_csv(out / f'in_{name}.csv', index=False, header=False, na_rep='NA')
        g, ice_seed = cv.alone(cv.run_gsi, X_obs, M, fold, seed), cv.SEED + 1000 * rep + r
        ice = cv.alone(cv.run_ice, X_obs, ice_seed)
        subset, time_subset, cpu_subset, _ = cv.alone(run_subset, X_obs, ice_seed, SUBSET)
        Z = dict(gsi=g['gsi'], ice=ice['ice'], subset=subset, exact=exact_draw(X, M, C, rng),
                 alone=np.where(M == 1, np.nanmean(X_obs, 0) + np.nanstd(X_obs, 0, ddof=1) * rng.standard_normal((n, d)), X))
        within_H = cdist(H, H).sum() / (len(H) * (len(H) - 1))
        row = dict(regime=regime, r=r, rep=rep, n=n, d=d, p=P, k=SUBSET, lambda_over_n=g['lbd'] / n, ed_complete=cv.energy_distance(X, H, within_H),
                   **{f'ed_{m}': cv.energy_distance(z, H, within_H) for m, z in Z.items()},
                   **{f'rmse_{m}': np.sqrt(((z - X)[M == 1] ** 2).mean()) for m, z in Z.items()},
                   cpu_cv=g['cpu_cv'], cpu_final=g['cpu_final'], cpu_ice=ice['cpu_ice'], cpu_subset=cpu_subset)
        np.savez_compressed(out / f'tmp_{name}_{os.getpid()}.npz', X=X, M=M.astype('i1'), H=H, C=C, fold=fold, cv_score=g['cv_score'], row=json.dumps(row), **Z)
        os.replace(out / f'tmp_{name}_{os.getpid()}.npz', out / f'run_{name}.npz')          # a file named run_... is always complete
        print(name, f"lambda/n {row['lambda_over_n']:g} | distance - complete, x1000:", *[f"{m} {1000 * (row[f'ed_{m}'] - row['ed_complete']):.2f}" for m in Z],
              '| rmse', *[f"{m} {row[f'rmse_{m}']:.2f}" for m in Z], flush=True)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
