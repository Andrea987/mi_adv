"""Real data: is a subset of 20 variables enough? GSI-UD, ICE with all the variables and ICE with 20 variables.
Protocol of superconductivity_heldout_experiment.py: rows without repetitions, random split, N rows hidden MCAR and imputed, all the others = test rows,
score = energy distance to the test rows (minus that of the complete rows).
superconductivity (81 variables): the rows, masks, GSI and ICE saved in results/superconductivity_n3000 are used, only the subset is run.
musk (166 variables): everything is run here, lambda / n by cross-validation on the same grid.

One repetition:  .venv311_sklearn191/bin/python real_data_subset.py <superconductivity|musk> <p_miss> <repetition> <out_dir>
Finished repetitions are skipped. in_*.csv are the same data for mice_subset.R.
"""
import json, os, shutil, sys
from pathlib import Path
import superconductivity_heldout_experiment as real   # distances in blocks, grid of lambda for real data
import numpy as np
import pandas as pd
from figure_cv_vs_ice_subset import run_subset        # ICE with k predictors, drawn with probability proportional to |correlation|

cv, SEED, SUBSET, SAVED = real.cv, real.SEED, 20, Path('results/superconductivity_n3000')
N = {'superconductivity': 3000, 'musk': 1598}


def features(data):
    if data == 'superconductivity':
        return pd.read_csv(real.DATA).iloc[:, :81].drop_duplicates().to_numpy(float)
    return pd.read_csv('datasets/musk_v2/data.csv').filter(regex=r'^f\d+$').drop_duplicates().to_numpy(float)


def main(data, p, rep, out):
    name, n = f'{data}_p{p}_rep{rep}', N[data]
    if (out / f'run_{name}.npz').exists():
        return print('already done', name)
    out.mkdir(parents=True, exist_ok=True)
    for f in [__file__, real.__file__, 'figure_cv_vs_ice_subset.py', *cv.CODE]:
        shutil.copy(f, out)
    F, seed = features(data), [SEED, rep, round(100 * p)]
    perm = np.random.default_rng([SEED, rep]).permutation(len(F))
    train, test, rng = perm[:n], perm[n:], np.random.default_rng(seed)
    M = rng.binomial(1, p, size=(n, F.shape[1]))
    fold = rng.permutation(n) % cv.K
    observed = np.where(M == 1, np.nan, F[train])
    mean, std = np.nanmean(observed, axis=0), np.nanstd(observed, axis=0)
    X_obs, X, H = (observed - mean) / std, (F[train] - mean) / std, (F[test] - mean) / std
    pd.DataFrame(X_obs).to_csv(out / f'in_{name}.csv', index=False, header=False, na_rep='NA')
    ice_seed, Z = SEED + 1000 * rep + round(100 * p), {}
    if data == 'superconductivity':
        z = np.load(SAVED / f'p{p}_rep{rep}.npz')
        assert (z['train'] == train).all() and (z['mask'] == M).all()          # same rows and same holes as the saved run
        saved = json.loads(str(z['row']))
        lbd = saved['lambda_over_n']
        for m in ['gsi', 'ice']:
            Z[m] = X.copy()
            Z[m][M == 1] = z[m]
    else:
        g = cv.alone(cv.run_gsi, X_obs, M, fold, seed)
        Z, lbd = dict(gsi=g['gsi'], ice=cv.alone(cv.run_ice, X_obs, ice_seed)['ice']), g['lbd'] / n
    Z['subset'] = cv.alone(run_subset, X_obs, ice_seed, SUBSET)[0]
    Z['alone'] = np.where(M == 1, rng.standard_normal(X.shape), X)              # every column drawn alone
    within_H = real.within(H)
    distance = {m: 2 * real.mean_distance(z, H) - real.within(z) - within_H for m, z in dict(Z, complete=X).items()}
    if data == 'superconductivity':
        assert max(abs(distance[m] - saved[f'ed_{m}']) for m in ['gsi', 'ice', 'complete']) < 1e-9
    row = dict(data=data, p=p, rep=rep, n=n, d=X.shape[1], k=SUBSET, lambda_over_n=lbd, **{f'ed_{m}': v for m, v in distance.items()},
               **{f'rmse_{m}': np.sqrt(((z - X)[M == 1] ** 2).mean()) for m, z in Z.items()})
    np.savez_compressed(out / f'tmp_{name}_{os.getpid()}.npz', train=train, test=test, M=M.astype('i1'), mean=mean, std=std, within_H=within_H, row=json.dumps(row),
                        **{m: z[M == 1] for m, z in Z.items()})
    os.replace(out / f'tmp_{name}_{os.getpid()}.npz', out / f'run_{name}.npz')               # a file named run_... is always complete
    print(name, f'lambda/n {lbd:g} | distance - complete, x1000:', *[f"{m} {1000 * (distance[m] - distance['complete']):.2f}" for m in Z],
          '| rmse', *[f"{m} {row[f'rmse_{m}']:.3f}" for m in Z], flush=True)


if __name__ == '__main__':
    main(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
