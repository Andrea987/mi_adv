"""Cross-validation of lambda + final GSI run, against ICE with BayesianRidge (sample_posterior=True), on Gaussian data.

Regimes  kf: n = 50, d = 100, ..., 500 (GSI-KF, d > n)       ud: n = 2d, d = 25, 50, 100, 200 (GSI-UD, n >= d, also inside the folds)
Data     every repetition has new training rows X, a new MCAR mask M (1 = missing) and 1000 new held-out rows H. All rows come from N(0, C),
         C = correlation matrix of the Gaussian of the high-dimension timing figure (first d columns). The methods only see X_obs.
GSI      lambda by 5-fold cross-validation on the rows of X_obs, score = observed-data Gaussian log-likelihood of the left-out rows
         (Stadler & Buhlmann, Sec. 2.3.4), grid on lambda / n; then one final run on all the rows.
ICE      scikit-learn >= 1.9 (version 1.6.1 draws with almost no noise when d > n); it has no lambda to tune.
Output   times (one thread, R sweeps everywhere) and energy distance between the imputed training rows and H (independent samples).

Run from the repository root:  .venv311_sklearn191/bin/python figure_cv_vs_ice_bayesian_ridge.py <kf|ud> <p_miss> <repetitions> <out_dir> [d,d,...]
Runs already saved in out_dir are skipped: the same command continues an interrupted experiment, or adds repetitions. One out_dir per regime and p_miss.
"""
import contextlib, io, json, os, platform, resource, shutil, subprocess, sys, time
from multiprocessing import get_context
from pathlib import Path
for v in ['VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[v] = '1'                   # before numpy is loaded
import numpy as np
import pandas as pd
import scipy, sklearn
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from threadpoolctl import threadpool_info
from tsp import gibb_sampl_sampling

assert tuple(map(int, sklearn.__version__.split('.')[:2])) >= (1, 9), 'the ICE of this scikit-learn draws with too little noise when d > n: use .venv311_sklearn191'

R, K, GRID, N_HELD, SEED = 10, 5, [0.001, 0.01, 0.1, 1.0, 10.0], 1000, 54321                      # GRID: values of lambda / n
LIST_D = {'kf': [100, 200, 300, 400, 500], 'ud': [25, 50, 100, 200]}
GSI = {'imputed_data': None, 'nbr_it_gibb_sampl': R, 'tsp': False, 'batch_size': 64, 'verbose': 0, 'initial_strategy': 'constant',
       'exponent_d': 0.75, 'sampling': True, 'intercept': True}
ICE = {'max_iter': R, 'sample_posterior': True, 'imputation_order': 'roman', 'initial_strategy': 'constant'}
TIMES = ['time_cv', 'time_final', 'time_ice', 'cpu_cv', 'cpu_final', 'cpu_ice', 'memory_gsi', 'memory_ice']                   # seconds, seconds, GB
CODE = [__file__, 'tsp.py', 'tsp_imputation.py', 'utils.py', 'serialization.py', 'imputations_method.py']


def alone(job, *args):                    # every job in a new process: GSI-UD is up to 4 times slower in a process where ICE has freed its memory
    with get_context('spawn').Pool(1) as pool:
        return pool.apply(job, args)


def clocks():                             # wall-clock time, processor time, peak memory of this process (GB)
    return time.perf_counter(), time.process_time(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def gsi(X_obs, M, lbd, seed):             # one completed data set
    np.random.seed(seed)                  # tsp.py draws with numpy's global generator
    with contextlib.redirect_stdout(io.StringIO()):
        return gibb_sampl_sampling({'data': np.where(M == 1, 0.0, X_obs), 'masks': M, 'lbd_reg': lbd, **GSI})


def loglik(Z, reg, X_obs, M):             # mean over the rows of X_obs of log N(x_obs; mu_obs, S_obs,obs) with S = cov(Z) + reg I
    mu, S, total = Z.mean(axis=0), np.cov(Z.T, ddof=0) + reg * np.eye(Z.shape[1]), 0.0
    for x, m in zip(X_obs, M):
        o = m == 0
        L = np.linalg.cholesky(S[np.ix_(o, o)])
        z = solve_triangular(L, x[o] - mu[o], lower=True)
        total -= 0.5 * z @ z + np.log(np.diag(L)).sum() + 0.5 * o.sum() * np.log(2 * np.pi)
    return total / len(X_obs)


def cross_validation(X_obs, M, fold, seed):
    score, time_fit, time_score, completed = np.zeros((K, len(GRID))), np.zeros((K, len(GRID))), np.zeros((K, len(GRID))), []
    for k in range(K):
        A, MA, B, MB = X_obs[fold != k], M[fold != k], X_obs[fold == k], M[fold == k]
        seen = (MA == 0).sum(axis=0).mean()                       # GSI adds lambda / |S| to the covariance, |S| = seen rows of a column
        for j, g in enumerate(GRID):
            t0 = time.perf_counter()
            Z = gsi(A, MA, g * len(A), seed + [k])                # same random numbers for every lambda of a fold
            t1 = time.perf_counter()
            score[k, j] = loglik(Z, g * len(A) / seen, B, MB)
            time_fit[k, j], time_score[k, j] = t1 - t0, time.perf_counter() - t1
            completed.append(Z)
    return dict(cv_score=score, cv_time_fit=time_fit, cv_time_score=time_score, cv_completed=completed)


def run_gsi(X_obs, M, fold, seed):
    t0, c0, _ = clocks()
    cv = cross_validation(X_obs, M, fold, seed)
    lbd = GRID[int(np.argmax(cv['cv_score'].mean(axis=0)))] * len(X_obs)
    t1, c1, _ = clocks()
    Z = gsi(X_obs, M, lbd, seed + [K])
    t2, c2, memory = clocks()
    return dict(cv, gsi=Z, lbd=lbd, time_cv=t1 - t0, time_final=t2 - t1, cpu_cv=c1 - c0, cpu_final=c2 - c1, memory_gsi=memory)


def run_ice(X_obs, seed):
    d, (t0, c0, _) = X_obs.shape[1], clocks()
    imputer = IterativeImputer(estimator=BayesianRidge(), random_state=seed, **ICE)
    Z = imputer.fit_transform(X_obs)
    t1, c1, memory = clocks()
    out, seq = dict(ice=Z, time_ice=t1 - t0, cpu_ice=c1 - c0, memory_ice=memory), imputer.imputation_sequence_          # R * d fitted regressions, sweep by sweep
    for name in ['alpha_', 'lambda_', 'intercept_', 'n_iter_']:   # alpha_ = 1 / noise variance, alpha_ and lambda_ are estimated by ICE
        out['ice_' + name.strip('_')] = np.array([getattr(s.estimator, name) for s in seq]).reshape(R, d)
    out['ice_coef_last_sweep'] = np.zeros((d, d))
    for s in seq[-d:]:
        out['ice_coef_last_sweep'][s.feat_idx, s.neighbor_feat_idx] = s.estimator.coef_
    return out


def energy_distance(Z, H, within_H):      # unbiased estimator (the i = j pairs are left out)
    n = len(Z)
    return 2 * cdist(Z, H).mean() - cdist(Z, Z).sum() / (n * (n - 1)) - within_H


def save_launch(folder, settings):        # code, versions and settings of this launch
    launch, shell = folder / time.strftime('launch_%Y-%m-%d_%H%M%S'), lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip()
    launch.mkdir(parents=True)
    for f in CODE:
        shutil.copy(f, launch)
    (launch / 'git_diff.patch').write_text(shell('git', 'diff', 'HEAD') + '\n')
    (launch / 'pip_freeze.txt').write_text(shell(sys.executable, '-m', 'pip', 'freeze') + '\n')
    json.dump(dict(settings, command=sys.argv, R=R, folds=K, grid_lambda_over_n=GRID, n_held=N_HELD, seed=SEED, GSI=GSI, ICE=ICE,
                   BayesianRidge=BayesianRidge().get_params(), git=shell('git', 'describe', '--always', '--dirty'), threads=threadpool_info(),
                   numpy_blas=np.show_config(mode='dicts')['Build Dependencies']['blas'],
                   versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
                   machine=[platform.platform(), shell('sysctl', '-n', 'machdep.cpu.brand_string'), shell('sysctl', '-n', 'hw.memsize')],
                   run_files='run_d<d>_rep<r>.npz: X complete training rows, M mask, H held-out rows, fold, cv_* (fold, lambda) scores, times and '
                             'completed training folds, gsi and ice imputed rows, ice_alpha/lambda/intercept/n_iter (sweep, feature), '
                             'ice_coef_last_sweep (feature, predictor), row = line of results.csv'), open(launch / 'metadata.json', 'w'), indent=1)


def main(regime, p, rep, folder, list_d):
    save_launch(folder, dict(regime=regime, p_miss=p, repetitions=rep, list_d=list_d))
    D = max(LIST_D[regime] + list_d)
    C = np.load('results/experiment_3_gaussian/data.npz')['cov_true'][:D, :D]
    C = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
    np.save(folder / 'true_covariance.npy', C)
    for r in range(rep):
        for d in list_d:
            file, n, seed = folder / f'run_d{d}_rep{r}.npz', 50 if regime == 'kf' else 2 * d, [SEED, r, d]
            if file.exists():
                continue
            rng, L = np.random.default_rng(seed), np.linalg.cholesky(C[:d, :d])
            X, H = rng.standard_normal((n, d)) @ L.T, rng.standard_normal((N_HELD, d)) @ L.T
            M = rng.binomial(1, p, size=(n, d))
            for i in np.where(M.all(axis=1))[0]:                  # a row left fully missing gets one entry back
                M[i, rng.integers(d)] = 0
            fold, X_obs, load = rng.permutation(n) % K, np.where(M == 1, np.nan, X), os.getloadavg()[0]
            jobs, out = [(run_gsi, X_obs, M, fold, seed), (run_ice, X_obs, SEED + 1000 * r + d)], {}
            try:
                for job in jobs if r % 2 == 0 else jobs[::-1]:    # GSI first in even repetitions, ICE first in odd ones
                    out.update(alone(*job))
            except Exception as error:                            # nothing is saved for this run: the same command tries it again
                print(f'FAILED {regime} p={p} rep {r} d={d}: {type(error).__name__} {error}', flush=True)
                continue
            within_H = cdist(H, H).sum() / (N_HELD * (N_HELD - 1))
            row = dict(regime=regime, p=p, d=d, n=n, rep=r, lambda_over_n=out['lbd'] / n, **{k: out[k] for k in TIMES},
                       ed_gsi=energy_distance(out['gsi'], H, within_H), ed_ice=energy_distance(out['ice'], H, within_H),
                       ed_complete=energy_distance(X, H, within_H), load=load, date=time.strftime('%Y-%m-%d %H:%M:%S'))
            out['cv_completed'] = np.array(out['cv_completed'], dtype='f4').reshape(K, len(GRID), -1, d)
            np.savez_compressed(folder / 'unfinished.npz', X=X, M=M.astype('i1'), H=H, fold=fold, row=json.dumps(row), **out)
            os.replace(folder / 'unfinished.npz', file)           # a file named run_... is always complete
            pd.DataFrame([row]).to_csv(folder / 'results.csv', mode='a', header=not (folder / 'results.csv').exists(), index=False)
            print(f"{regime} p={p} rep {r} d={d} n={n}: lambda/n {row['lambda_over_n']:g} | CV {row['time_cv']:.2f} s + final {row['time_final']:.2f} s, "
                  f"ICE {row['time_ice']:.2f} s | distance GSI {row['ed_gsi']:.3f} ICE {row['ed_ice']:.3f} complete {row['ed_complete']:.3f}", flush=True)


if __name__ == '__main__':
    regime = sys.argv[1]
    main(regime, float(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]), [int(d) for d in sys.argv[5].split(',')] if len(sys.argv) > 5 else LIST_D[regime])
