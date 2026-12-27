"""
How much of the time of ICE in figure_cv_vs_ice_bayesian_ridge.py (d > n) comes from the code of scikit-learn 1.9.1?

In every regression BayesianRidge computes the full d x d matrix of right singular vectors and the d x d posterior covariance, although
the draws need only the predictive variances. Here the same regression uses the thin SVD: same alpha, lambda and coefficients, same draws.
The saved data sets are imputed again with the same seeds, and the result is compared with the saved imputation (column difference).

Run from the repository root:  .venv311_sklearn191/bin/python figure_cv_vs_ice_thin_svd.py          (runs already in the csv are skipped)
"""
from figure_cv_vs_ice_bayesian_ridge import ICE, SEED, alone, clocks          # first: it sets one thread before numpy is loaded
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.linear_model._base import _preprocess_data
from sklearn.utils.validation import validate_data

FOLDER = Path('results/experiment_cv_vs_ice_br')


class ThinBayesianRidge(BayesianRidge):

    def fit(self, X, y):                  # _bayes.py of scikit-learn 1.9.1, with the thin SVD and without the d x d matrix sigma_
        X, y = validate_data(self, X, y, dtype=[np.float64, np.float32], force_writeable=True, y_numeric=True)
        n, d = X.shape
        alpha, lbd = 1 / (y.var() + np.finfo(float).eps), 1.0
        X, y, self.X_offset_, y_offset, scale, _ = _preprocess_data(X, y, fit_intercept=True, copy=True, sample_weight=None, rescale_with_sw=True)
        U, S, self.Vh_ = linalg.svd(X, full_matrices=False)
        self.S2_, Xy = S ** 2, X.T @ y
        for i in range(self.max_iter):
            coef, sse = self._update_coef_(X, y, n, d, Xy, U, self.Vh_, self.S2_, alpha, lbd)
            gamma = np.sum(alpha * self.S2_ / (lbd + alpha * self.S2_))
            lbd = (gamma + 2 * self.lambda_1) / (np.sum(coef ** 2) + 2 * self.lambda_2)
            alpha = (n - gamma + 2 * self.alpha_1) / (sse + 2 * self.alpha_2)
            if i > 0 and np.sum(np.abs(previous - coef)) < self.tol:
                break
            previous = coef.copy()
        self.coef_, _ = self._update_coef_(X, y, n, d, Xy, U, self.Vh_, self.S2_, alpha, lbd)
        self.alpha_, self.lambda_ = alpha, lbd
        self._set_intercept(self.X_offset_, y_offset, scale)
        return self

    def predict(self, X, return_std=False):
        mean = self._decision_function(X)
        if not return_std:
            return mean
        X = X - self.X_offset_
        P = (X @ self.Vh_.T) ** 2         # x' sigma x: the part along the singular vectors, and the rest, where sigma = 1 / lambda
        var = P @ (1 / (self.alpha_ * self.S2_ + self.lambda_)) + ((X ** 2).sum(axis=1) - P.sum(axis=1)) / self.lambda_
        return mean, np.sqrt(var + 1 / self.alpha_)


def run_thin(X_obs, seed):
    t0, c0, _ = clocks()
    Z = IterativeImputer(estimator=ThinBayesianRidge(), random_state=seed, **ICE).fit_transform(X_obs)
    t1, c1, memory = clocks()
    return Z, t1 - t0, c1 - c0, memory


if __name__ == '__main__':
    out = FOLDER / 'results_thin_svd.csv'
    done = pd.read_csv(out)[['p', 'd', 'rep']].values.tolist() if out.exists() else []
    for file in sorted(FOLDER.glob('kf_p*/run_*.npz'), key=lambda f: (f.stem[-1], f.parent.name, f.stem)):
        saved = np.load(file)
        q = json.loads(str(saved['row']))
        if [q['p'], q['d'], q['rep']] in done:
            continue
        Z, time_thin, cpu_thin, memory_thin = alone(run_thin, np.where(saved['M'] == 1, np.nan, saved['X']), SEED + 1000 * q['rep'] + q['d'])
        row = dict(regime='kf', p=q['p'], d=q['d'], rep=q['rep'], time_thin=time_thin, cpu_thin=cpu_thin, memory_thin=memory_thin,
                   time_ice=q['time_ice'], time_gsi=q['time_cv'] + q['time_final'], difference=np.abs(Z - saved['ice']).max())
        pd.DataFrame([row]).to_csv(out, mode='a', header=not out.exists(), index=False)
        print(f"kf p={q['p']} rep {q['rep']} d={q['d']}: ICE thin SVD {time_thin:.2f} s | ICE scikit-learn {q['time_ice']:.2f} s | GSI-KF with CV {row['time_gsi']:.2f} s "
              f"| largest difference with the saved imputation {row['difference']:.0e}", flush=True)
