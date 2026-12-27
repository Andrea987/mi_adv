"""Finer cross-validation for GSI on the saved runs of figure_subset_factors.py. Their grid of lambda / n has a factor 10 between two values, too coarse
when d > n: the noise of GSI's draws is then almost proportional to lambda. Here the step is halved twice (factors 10^(1/2) and 10^(1/4)): each time the
two neighbours of the best value are added (same folds, same score, same random numbers) and the final GSI run is done again if the choice changed.
In total 9 values x 5 folds + 1 final run instead of 5 x 5 + 1. ICE needs nothing: it tunes itself in every regression.
Run from the repository root:  .venv311_sklearn191/bin/python figure_subset_factors_lambda.py <run_*.npz> ...
Writes fine_*.npz (first halving) and finer_*.npz (second halving, used in the figure) next to each run; finished files are kept.
"""
import json, os, sys, time
from pathlib import Path
import figure_cv_vs_ice_bayesian_ridge as cv
import numpy as np

COARSE, STEPS = list(cv.GRID), {'fine_': 10 ** 0.5, 'finer_': 10 ** 0.25}
for file in map(Path, sys.argv[1:]):
    z = np.load(file)
    row, X, M, Z = json.loads(str(z['row'])), z['X'], z['M'], z['gsi']
    n, seed, X_obs = row['n'], [cv.SEED, row['r'], row['rep'], row['d']], np.where(M == 1, np.nan, X)
    best, score, path = row['lambda_over_n'], dict(zip(COARSE, z['cv_score'].mean(axis=0))), [row['lambda_over_n']]
    for prefix, step in STEPS.items():
        out = file.with_name(file.name.replace('run_', prefix))
        if out.exists():
            saved = np.load(out)
            best, score, Z = float(saved['lambda_over_n']), dict(zip(saved['grid'].tolist(), saved['cv_score'])), saved['gsi']
        else:
            t0, before = time.process_time(), best
            cv.GRID = [best / step, best * step]
            score.update(zip(cv.GRID, cv.cross_validation(X_obs, M, z['fold'], seed)['cv_score'].mean(axis=0)))
            best = max(score, key=score.get)
            Z = Z if best == before else cv.gsi(X_obs, M, best * n, seed + [cv.K])
            tmp = out.with_name(f'tmp_{os.getpid()}_{out.name}')
            np.savez_compressed(tmp, gsi=Z, lambda_over_n=best, grid=np.array(sorted(score)), cv_score=np.array([score[g] for g in sorted(score)]), cpu=time.process_time() - t0)
            os.replace(tmp, out)
        path.append(best)
    print(f"{file.stem[4:]}: lambda/n", ' -> '.join(f'{b:.3g}' for b in path), '| scores', ' '.join(f'{g:.3g}: {score[g]:.1f}' for g in sorted(score)), flush=True)
