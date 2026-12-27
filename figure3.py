import numpy as np
import matplotlib.pyplot as plt
import time
import copy
from tsp import gibb_sampl_over_parametrized_sampling, gibb_sampl_over_parametrized, gibb_sampl_sampling
from generate import generate_mask_with_bounded_flip, generate_masks_mnar
from utils import generate_matrix_with_bounded_flip
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from scipy.sparse.linalg import LinearOperator, cg
from sklearn.linear_model import BayesianRidge, Ridge
import pandas as pd
from pathlib import Path
import json, os, platform, shutil, subprocess
from datetime import datetime
import scipy, sklearn



np.random.seed(54321)

### Assumption: to avoid numerical issue, we should renormalize the data
### that's not super realistic of course




def time_comparison_high_dimensional_cleaned(out_dir="results/experiment_3_gaussian", rep=20, n_test=1000):
    # results/ is not under git: never write into a folder that already holds results
    folder = Path(out_dir)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} is not empty, choose a new out_dir")
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(__file__, folder / "figure3_used.py")  # exact script of this run
    start_stamp = datetime.now().isoformat(timespec='seconds')
    print("Suppose d>n")
    print("\n\nstarting plot some graph 2(). In this function we go through the probabilities\n")
    #list_n = [300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000]
    #list_d = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200]
    #list_n = [125, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000]
    #list_d = [20, 30, 40, 50, 60, 70, 80, 90, 100]
    list_n = [50]  # increasing order
    list_d = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000]  # increasing order
    n, d = list_n[-1], list_d[-1]
    print(n, d)
    #list_p_seen_true = [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.30, 0.25, 0.20, 0.15, 0.1, 0.05, 0.01]
    #list_p_seen_true = [0.99, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.01]
    #list_p_seen_true = [0.95, 0.9, 0.85, 0.8, 0.75, 0.70, 0.65, 0.60, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.01]
    #list_p_seen_true = [0.5, 0.45, 0.4, 0.35, 0.30, 0.25, 0.20, 0.15, 0.1, 0.05, 0.01]
    #list_p_seen_true = [0.05, 0.01, 0.005]
    lbd = 1.01 + 0.0
    #print("sqrt n ", np.sqrt(n), "n ** (3/4) / n", (n ** (3/4)) / n)
    #print("n ** (3/4)", n ** (3/4))
    # Gaussian data, same random mean and covariance as thesis Fig. 2 (until 2 Dec 2026: Uniform[0,1] entries, see git e97c31f)
    mean_true = np.random.rand(d)
    C = np.random.rand(d, d)
    cov_true = C.T @ C + np.eye(d) * 0.1
    X_all = np.random.multivariate_normal(mean_true, cov_true, size=n + n_test)
    X_all = (X_all - mean_true) / np.sqrt(n)  # true mean removed; normalization so that X.T @ X is close to the covariance
    X, X_test = X_all[:n], X_all[n:]  # X_test: held-out sample from the same Gaussian, never seen by the methods

    exponent = (n ** (3/4)) / n
    p_miss = 0.6  # prob miss
    M = np.random.binomial(n=1, p=p_miss, size= (n, d))
    for ii in range(d):
        nbr = np.random.randint(0, n)
        if np.sum(M[:, ii]) == n:
            print("add a random seen component")
            M[nbr, ii] = 0

    X_nan = X.copy()
    X_nan[M==1] = np.nan
    # complete data actually used (already centred and / sqrt(n)), mask (1 = missing), held-out set; a run with d columns uses the first d columns
    np.savez_compressed(folder / "data.npz", X=X, M=M, X_test=X_test, mean_true=mean_true, cov_true=cov_true)
    R = 2
    tsp_switch = False
    intercept_switch = True
    df = pd.DataFrame(columns=['p_seen', 'time_my', 'time_skl', 'time_bsl'])
    list_df = []
    time_my_array = np.zeros((rep, len(list_d)))
    time_skl_array = np.zeros((rep, len(list_d)))
    max_diff = np.zeros((rep, len(list_d)))   # max |GSI-KF - ICE| over all entries
    load_1min = np.zeros((rep, len(list_d)))  # machine load average when each run starts
    imputations = {}                          # X, M are the same in every rep, so the outputs of rep 0 are kept
    for r in range(rep):
        print("\n\nREPETITION: ", r, "\n")
        df = pd.DataFrame(columns=['p_seen', 'time_my', 'time_skl', 'time_bsl'])
        for k, d_k in enumerate(list_d):
            print("\n\n CURRENT DIMENSION ", d_k)
            MM = M[0:n, 0:d_k]
            #F = n_j * ones - MM.T @ MM - (np.ones_like(MM.T) - MM.T) @ (np.ones_like(MM) - MM)
            print("nbr seen components ", n - np.sum(MM, axis=0))
            print("nbr missing components ", np.sum(MM, axis=0))
            print("2 * n * p1 * (1-p1):   ", 2 * n * p_miss * (1-p_miss))
            #FF = flip_matrix(M.T)
            #ones_d = np.ones(d_i)
            #F = n * ones - M.T @ M - (np.ones_like(M.T) - M.T) @ (np.ones_like(M) - M)
            #F = np.outer(ones_d, np.sum(M, axis=0)) + np.outer(np.sum(M.T, axis=1), ones_d) - 2 * M_s.T @ M_s
            #print("flip matrix in make mask with bounded flip\n", F[0:8, 0:8])
            info_dic = {
                'data': X[0:n, 0:d_k],
                'masks': M[0:n, 0:d_k],
                'imputed_data': None,
                'nbr_it_gibb_sampl': R,
                'lbd_reg': lbd,
                'tsp': tsp_switch,
                'batch_size': 64,
                'verbose': 0,
                'initial_strategy': 'constant',
                'exponent_d': 0.75,
                'sampling': False,
                'intercept': intercept_switch
            }
            info_dic_baseline = copy.deepcopy(info_dic)
            info_dic_baseline['tsp'] = False

            load_1min[r, k] = os.getloadavg()[0]
            start_time_gibb_sampl = time.time()
            X_my = gibb_sampl_sampling(info_dic)
            end_time_gibb_sampl = time.time()
            print("current dimension ", d_k)
            print(f"Execution time: {end_time_gibb_sampl - start_time_gibb_sampl:.4f} seconds")
            t_my = end_time_gibb_sampl - start_time_gibb_sampl  # total time my
            print("\nend my gibb sampling\n")

            print("It imputer Ridge Reg")
            ice_skl = IterativeImputer(estimator=Ridge(fit_intercept=intercept_switch, alpha=lbd), imputation_order='roman', max_iter=R, initial_strategy='constant', verbose=0)
            start_skl = time.time()
            res_skl = ice_skl.fit_transform(X_nan[0:n, 0:d_k])
            end_skl = time.time()     # toc
            t_skl = end_skl - start_skl  # total time iterative imputer ridge
            print("current dimension ", d_k)
            print(f"Elapsed time no 4 iterative imputer Ridge Reg prec: {end_skl - start_skl:.4f} seconds\n\n")
            max_diff[r, k] = np.max(np.abs(X_my - res_skl))
            if r == 0:
                imputations[f"gsi_kf_d{d_k}"] = X_my
                imputations[f"ice_d{d_k}"] = res_skl
            # TESTING IF OUTPUT IS THE SAME: checked, not asserted, so that a long run is never lost (max_diff is saved)
            if max_diff[r, k] > 1e-6 * np.abs(res_skl).max():
                print(f"WARNING: GSI-KF and ICE differ by {max_diff[r, k]:.2e} at d = {d_k}")
            print("END SKL,\n\n START BASELINE")
            start_baseline = time.time()   # tic
            #res4 = ice4.fit_transform(X_nan[0:n_j, 0:d_i])
            #X_my_baseline = gibb_sampl_no_modification(info_dic)
            #info_dic['tsp'] = False
            #X_my_baseline = gibb_sampl(info_dic_baseline)  
            # print("result IterativeImptuer with Ridge\n", res4)
            end_baseline = time.time()     # toc
            t_bsl = end_baseline - start_baseline
            total_time_baseline = end_baseline - start_baseline
            if info_dic_baseline['tsp'] == False:
                print("CHECK IF WVERYTHING IS CORRECT")
                #np.testing.assert_allclose(X_my_baseline, res_skl)

            df.loc[len(df)] = [d_k, t_my, t_skl, t_bsl]
            print("current prob seen ", d_k)
            print(f"Elapsed time no 4 iterative imputer baseline prec: {end_baseline - start_baseline:.4f} seconds\n\n")
            #if not info_dic['tsp']:
            #np.testing.assert_allclose(X_my, res4)
            #print("test baseline ended successfully")  
        list_df.append(df) 
    final_df = pd.DataFrame(np.zeros((len(list_d), 4)), columns=['p_seen', 'time_my', 'time_skl', 'time_bsl'])
    print("FINAL DF\n")
    print(final_df)
    for s in list_df:
        final_df = final_df + s
        #print(final_df)
    final_df = final_df / rep
    print("list df \n ", list_df)
    print("\nfinal df\n", final_df)
    print("\n\n SHOW THE RESULTS")
    
    for j in range(rep):
        time_my_array[j, :] = list_df[j]['time_my']
        time_skl_array[j, :] = list_df[j]['time_skl']
    print(time_my_array)
    print(time_skl_array)
    np.save(folder / "time_my_array.npy", time_my_array)
    np.save(folder / "time_skl_array.npy", time_skl_array)
    np.save(folder / "list_d.npy", np.array(list_d))
    np.save(folder / "size.npy", np.array([n]))
    np.save(folder / "dim.npy", np.array([d]))
    np.save(folder / "R.npy", np.array([R]))
    np.save(folder / "rep.npy", np.array([rep]))
    np.save(folder / "prob_miss.npy", np.array([p_miss]))
    np.save(folder / "max_diff.npy", max_diff)
    np.save(folder / "load_1min.npy", load_1min)
    np.savez_compressed(folder / "imputations.npz", **imputations)

    meta = {'n': n, 'n_test': n_test, 'list_d': list_d, 'p_miss': p_miss, 'lbd': lbd, 'R': R, 'rep': rep, 'seed': 54321,
            'data': 'N(mean_true, cov_true), mean_true ~ U[0,1]^d, cov_true = C.T C + 0.1 I with C ~ U[0,1]^(d x d) (as thesis Fig. 2); '
                    'true mean removed, divided by sqrt(n); X (n rows) and X_test (n_test rows, held-out, used by figure3_bayesian_ridge.py) '
                    'from one draw; X and M reused in every rep',
            'max_diff': 'max |GSI-KF - ICE| over all entries, per rep and d (both deterministic: same imputation up to rounding)',
            'GSI-KF': 'tsp.gibb_sampl_sampling (d > n branch), sampling=False, initial_strategy constant, intercept True',
            'ICE': 'IterativeImputer(Ridge(alpha=lbd, fit_intercept=True), imputation_order=roman, max_iter=R, initial_strategy=constant)',
            'timer': 'time.time() around one call, total over R sweeps (plot_fig_3 divides by R)',
            'start': start_stamp, 'end': datetime.now().isoformat(timespec='seconds'),
            'git': subprocess.run(['git', 'describe', '--always', '--dirty'], capture_output=True, text=True).stdout.strip(),
            'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__},
            'threads': {v: os.environ.get(v) for v in ['VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS']},
            'cpu': subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip(),
            'platform': platform.platform()}
    with open(folder / "metadata.json", "w") as f:
        json.dump(meta, f, indent=1)



def plot_fig_3():

    n = np.load("results/experiment_3/size.npy")
    d = np.load("results/experiment_3/dim.npy")
    R = np.load("results/experiment_3/R.npy")
    rep = np.load("results/experiment_3/rep.npy")
    p_miss = np.load("results/experiment_3/prob_miss.npy")
    list_d = np.load("results/experiment_3/list_d.npy")
    time_my_array = np.load("results/experiment_3/time_my_array.npy") / R  # Average time for one iteration
    time_skl_array = np.load("results/experiment_3/time_skl_array.npy") / R  # Average time for one iteration
    
    print("size dts: ", n, ", repetitons: ", rep)
    print("dimemsions: ", list_d)

    time_my_array_mean = time_my_array.mean(axis=0)
    time_my_array_std = time_my_array.std(axis=0)
    time_skl_array_mean = time_skl_array.mean(axis=0)
    time_skl_array_std = time_skl_array.std(axis=0)
    print("means")
    print(time_my_array_mean)
    print(time_skl_array_mean)
    print(time_my_array_std)
    print(time_skl_array_std)

    clr = ['blue', 'green', 'red', "orange", "purple", "brown", 'black', 'cyan', 'magenta', 'yellow']
    plt.figure(figsize=(12, 6))
    plt.plot(list_d, time_my_array_mean, label="GSI-KF", marker="o", color=clr[0])
    plt.plot(list_d, time_skl_array_mean, label="ice + ridge", marker="*", color=clr[1])
    #plt.plot(list_p_seen_true, final_df['time_bsl'], label="baseline  , dim: " + str(d), marker="s", color=clr[2])

    #plt.plot(x, mean, label="Mean")

    plt.fill_between(
        list_d,
        time_my_array_mean - time_my_array_std,
        time_my_array_mean + time_my_array_std,
        alpha=0.3,
        color="blue",
        label="±1 std"
    )

    plt.fill_between(
        list_d,
        time_skl_array_mean - time_skl_array_std,
        time_skl_array_mean + time_skl_array_std,
        alpha=0.3,
        color="green",
        label="±1 std"
    )

    plt.legend(fontsize=22)
    plt.xlabel("Dimension", fontsize=26)
    plt.ylabel("Average Time", fontsize=26)
    plt.tick_params(axis='both', labelsize=22)
    plt.grid()
    plt.tight_layout()
    plt.savefig("results/experiment_3/Figure_3_high_dimension.pdf")
    plt.show()




if __name__ == "__main__":
    # time_comparison_high_dimensional_cleaned()
    plot_fig_3()


