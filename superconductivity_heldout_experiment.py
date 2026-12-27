"""Real data: GSI-UD (lambda by cross-validation) against ICE (BayesianRidge) on Superconductivity (UCI id 464, 81 features).

Repeated rows are removed (15,170 left). Every repetition draws a new random split: N = 3000 rows are hidden MCAR and imputed, all the
others (12,170 complete rows) are the test set. Same split and same mask for both methods, R = 10 sweeps, same zero start.
lambda / n is chosen inside the 3000 rows only: 5 folds, observed-data log-likelihood of the left-out rows, as in the Gaussian figures.
Score: energy distance between the imputed rows and the test rows, minus the same distance for the complete rows (0 = nothing was missing).

One repetition:  .venv311_sklearn191/bin/python superconductivity_heldout_experiment.py <p_miss> <repetition> <out_dir>
Finished repetitions are skipped. Times are only meaningful if one repetition runs at a time.
"""
import json, os, shutil, sys, time
from pathlib import Path
import figure_cv_vs_ice_bayesian_ridge as cv          # gsi, cross-validation, ICE and the one-thread settings of the Gaussian figures
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

N, SEED, DATA = 3000, 2026, 'datasets/superconductivity/data.csv'
cv.GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]              # lambda / n; lower than for the Gaussian figures


def mean_distance(A, B):                              # in blocks, to keep the memory small
    return sum(cdist(A[i:i + 1000], B).sum() for i in range(0, len(A), 1000)) / (len(A) * len(B))


def within(A):                                        # i = j pairs left out: unbiased
    return mean_distance(A, A) * len(A) / (len(A) - 1)


def main(p, rep, out):
    file = out / f'p{p}_rep{rep}.npz'
    if file.exists():
        return print('already done', file)
    out.mkdir(parents=True, exist_ok=True)
    for f in [__file__, *cv.CODE]:
        shutil.copy(f, out)
    F = pd.read_csv(DATA).iloc[:, :81].drop_duplicates().to_numpy(float)       # column 82 is the target
    perm = np.random.default_rng([SEED, rep]).permutation(len(F))
    train, test = perm[:N], perm[N:]
    rng = np.random.default_rng([SEED, rep, round(100 * p)])
    M = rng.binomial(1, p, size=(N, F.shape[1]))
    fold = rng.permutation(N) % cv.K
    observed = np.where(M == 1, np.nan, F[train])
    mean, std = np.nanmean(observed, axis=0), np.nanstd(observed, axis=0)      # what the user of the method can compute
    X_obs, X, H = (observed - mean) / std, (F[train] - mean) / std, (F[test] - mean) / std
    jobs = [(cv.run_gsi, X_obs, M, fold, [SEED, rep, round(100 * p)]), (cv.run_ice, X_obs, SEED + 1000 * rep + round(100 * p))]
    res = {}
    for job in jobs if rep % 2 == 0 else jobs[::-1]:                           # each in a new process, order alternated
        res.update(cv.alone(*job))
    wH, rows = within(H), {}
    for name, Y in [('complete', X), ('gsi', res['gsi']), ('ice', res['ice']), ('col_mean', np.where(M == 1, 0.0, X))]:
        rows[name] = 2 * mean_distance(Y, H) - within(Y) - wH
    row = dict(p=p, rep=rep, lambda_over_n=res['lbd'] / N, **{f'ed_{k}': v for k, v in rows.items()},
               rmse_gsi=np.sqrt(((res['gsi'] - X)[M == 1] ** 2).mean()), rmse_ice=np.sqrt(((res['ice'] - X)[M == 1] ** 2).mean()),
               **{k: res[k] for k in cv.TIMES}, load=os.getloadavg()[0], date=time.strftime('%Y-%m-%d %H:%M'))
    np.savez_compressed(out / f'tmp_p{p}_rep{rep}.npz', train=train, test=test, mask=M.astype('i1'), fold=fold, mean=mean, std=std, grid=cv.GRID,
                        gsi=res['gsi'][M == 1], ice=res['ice'][M == 1], cv_score=res['cv_score'], cv_time_fit=res['cv_time_fit'],
                        ice_alpha=res['ice_alpha'], ice_lambda=res['ice_lambda'], row=json.dumps(row))
    os.replace(out / f'tmp_p{p}_rep{rep}.npz', file)                           # a file named p..._rep... is always complete
    print(f"p={p} rep {rep}: lambda/n {row['lambda_over_n']:g} | x1000, minus complete: GSI {1e3 * (rows['gsi'] - rows['complete']):.2f} "
          f"ICE {1e3 * (rows['ice'] - rows['complete']):.2f} column mean {1e3 * (rows['col_mean'] - rows['complete']):.0f} | "
          f"CV {res['time_cv']:.0f} s, GSI {res['time_final']:.1f} s, ICE {res['time_ice']:.1f} s", flush=True)


if __name__ == '__main__':
    main(float(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
