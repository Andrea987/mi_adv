"""ICE with the 20 MOST CORRELATED variables on the finished runs of figure_subset_factors.py.
scikit-learn draws its n_nearest_features at random (probability proportional to |correlation|); here the largest ones are kept, as in quickpred of mice.
Everything else is the same as in run_subset: BayesianRidge, sweeps, random seed, correlations of the data filled with zeros.
Run from the repository root:  .venv311_sklearn191/bin/python figure_subset_factors_top.py <run_*.npz> ...      writes top_<name>.npz next to each run.
"""
import json, os, sys, time
from pathlib import Path
import figure_cv_vs_ice_bayesian_ridge as cv          # one thread
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge


class MostCorrelated(IterativeImputer):
    def _get_neighbor_feat_idx(self, n_features, feat_idx, abs_corr_mat):
        return np.argsort(-abs_corr_mat[:, feat_idx])[:self.n_nearest_features]


for file in map(Path, sys.argv[1:]):
    out = file.with_name(file.name.replace('run_', 'top_'))
    if out.exists():
        continue
    z = np.load(file)
    row, X, M, start = json.loads(str(z['row'])), z['X'], z['M'] == 1, time.process_time()
    imputer = MostCorrelated(estimator=BayesianRidge(), random_state=cv.SEED + 1000 * row['rep'] + row['r'], n_nearest_features=row['k'], **cv.ICE)
    Z = imputer.fit_transform(np.where(M, np.nan, X))
    cpu = time.process_time() - start
    assert np.array_equal(Z[~M], X[~M]) and all(len(s.neighbor_feat_idx) == row['k'] for s in imputer.imputation_sequence_)
    np.savez_compressed(file.with_name(f'tmptop_{out.stem}_{os.getpid()}.npz'), top=Z, cpu=cpu)
    os.replace(file.with_name(f'tmptop_{out.stem}_{os.getpid()}.npz'), out)
    print(out.stem, f"rmse {np.sqrt(((Z - X)[M] ** 2).mean()):.3f}", f'{cpu:.1f} s', flush=True)
