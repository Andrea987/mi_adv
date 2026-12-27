import numpy as np
import matplotlib.pyplot as plt
import time
import json
import os
import shutil
import sklearn
from pathlib import Path
from tsp import gibb_sampl_under_parametrized_sampling
from sklearn.linear_model import Ridge
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer


SEED = 54321
np.random.seed(SEED)


def run_multiple_missing_per_column_over_d_alpha(list_d, alpha, save_folder, nbr_missing=1, nbr_trials=5, lbd=1.0, R=1):
    # n is tied to d through n = round(alpha * d), alpha > 1 fixed, so the ratio n/d
    # stays constant as d grows (instead of fixing n and only growing d).
    # for every feature (column) we hide exactly nbr_missing components (distinct rows picked at random),
    # and compare the time of our Gibbs sampler (under-parametrized, sampling) against
    # IterativeImputer(Ridge(fit_intercept=True)). Raw per-trial timings are saved to disk
    # so results can be replotted later without rerunning the experiment.
    print(f"\n\nstarting run_multiple_missing_per_column_over_d_alpha, d range {list_d[0]}-{list_d[-1]}, alpha={alpha}, {nbr_missing} missing per column\n")
    assert alpha > 1, "alpha must be > 1 so that n > d always"
    list_n = [int(round(alpha * d)) for d in list_d]
    folder = Path(save_folder)
    folder.mkdir(parents=True, exist_ok=True)
    for f in ["figure2_multiple_missing_per_feature_alpha_sweep.py", "tsp.py", "utils.py"]:  # the code that produced the results
        shutil.copy(Path(__file__).parent / f, folder)
    started = time.ctime()

    times_gibb_sampl = np.zeros((len(list_d), nbr_trials))
    times_ridge = np.zeros((len(list_d), nbr_trials))
    max_diff = np.zeros((len(list_d), nbr_trials))  # max |GSI-UD - ICE|: both compute the same imputation
    load_1min = np.zeros((len(list_d), nbr_trials))  # load of the laptop: other programs slow both methods

    for j, (d, n) in enumerate(zip(list_d, list_n)):
        print(f"\n\ncurrent dim d = {d}, size n = {n} (alpha={alpha})")
        for trial in range(nbr_trials):
            print(f"  trial {trial + 1}/{nbr_trials}")
            mean = np.random.rand(d)
            cov = np.random.rand(d, d)
            cov = cov.T @ cov + np.eye(d) * 0.1
            X = np.random.multivariate_normal(mean, cov, size=n)
            X = X - np.mean(X, axis=0)  # center the columns
            X = X / np.sqrt(n)  # renormalize so X.T @ X stays close to the true covariance, avoiding numerical blow-up

            M = np.zeros((n, d), dtype=int)
            missing_rows = np.argsort(np.random.rand(n, d), axis=0)[:nbr_missing]  # nbr_missing distinct random rows per column
            M[missing_rows, np.arange(d)] = 1

            X_nan = X.copy()
            X_nan[M == 1] = np.nan

            info_dic = {
                'data': X,
                'masks': M,
                'imputed_data': None,
                'initial_strategy': 'constant',
                'exponent_d': 0.75,
                'nbr_it_gibb_sampl': R,
                'lbd_reg': lbd,
                'tsp': False,
                'batch_size': 64,
                'verbose': 0,
                'sampling': False,
                'intercept': True
            }

            start_gibb = time.time()
            X_gibb = gibb_sampl_under_parametrized_sampling(info_dic)
            end_gibb = time.time()
            times_gibb_sampl[j, trial] = end_gibb - start_gibb
            print(f"  Execution time gibb sampl: {times_gibb_sampl[j, trial]:.4f} seconds")

            ice = IterativeImputer(estimator=Ridge(fit_intercept=True, alpha=lbd, tol=0.0),
                                    imputation_order='roman', max_iter=R,
                                    initial_strategy=info_dic['initial_strategy'], verbose=0)
            start_ridge = time.time()
            X_ice = ice.fit_transform(X_nan)
            end_ridge = time.time()
            times_ridge[j, trial] = end_ridge - start_ridge
            print(f"  Execution time IterativeImputer(Ridge): {times_ridge[j, trial]:.4f} seconds")
            max_diff[j, trial] = np.abs(X_gibb - X_ice).max()
            print(f"  max |GSI-UD - ICE|: {max_diff[j, trial]:.1e}")
            load_1min[j, trial] = os.getloadavg()[0]
            # everything of this trial: true law (mean, cov), data X as given to both methods, mask (1 = missing),
            # imputed values of both methods at the missing entries (in the order of X[mask == 1]), times
            np.savez_compressed(folder / f"d{d}_trial{trial}.npz", mean=mean, cov=cov, X=X, mask=M,
                                gsi_ud=X_gibb[M == 1], ice=X_ice[M == 1], time_gsi_ud=times_gibb_sampl[j, trial],
                                time_ice=times_ridge[j, trial], load_1min=load_1min[j, trial])

        print(f"d={d}, n={n}: gibb sampl mean={times_gibb_sampl[j].mean():.4f}s std={times_gibb_sampl[j].std():.4f}s, "
              f"ridge mean={times_ridge[j].mean():.4f}s std={times_ridge[j].std():.4f}s")

    np.save(folder / "times_gibb_sampl.npy", times_gibb_sampl)
    np.save(folder / "times_ridge.npy", times_ridge)
    np.save(folder / "max_diff.npy", max_diff)
    np.save(folder / "list_d.npy", np.array(list_d))
    np.save(folder / "list_n.npy", np.array(list_n))
    np.save(folder / "params.npy", np.array([alpha, lbd, R, nbr_trials]))
    np.save(folder / "load_1min.npy", load_1min)

    metadata = {
        "alpha": alpha,
        "lbd_reg": lbd,
        "nbr_it_gibb_sampl": R,
        "nbr_trials": nbr_trials,
        "seed": SEED,
        "list_d": list(list_d),
        "list_n": list_n,
        "mask": f"{nbr_missing} missing entries per column (distinct rows picked uniformly at random per column)",
        "nbr_missing_per_column": nbr_missing,
        "initial_strategy": "constant",
        "exponent_d": 0.75,
        "intercept": True,
        "sampling": False,
        "tsp": False,
        "batch_size": 64,
        "ridge_estimator": "Ridge(fit_intercept=True, tol=0.0)",
        "iterative_imputer_imputation_order": "roman",
        "data": "X ~ N(mean, cov), mean ~ U[0,1]^d, cov = A^T A + 0.1 I, A ~ U[0,1]^(d x d); columns centered, divided by sqrt(n)",
        "files": "d<d>_trial<t>.npz: mean, cov, X, mask, gsi_ud, ice (values at mask == 1), times, load; *.npy: arrays over (d, trial)",
        "code": "copies of this script, tsp.py and utils.py (utils.swm_formula with the exact Woodbury formula Q @ U: fix of 5 Dec 2026)",
        "started": started,
        "finished": time.ctime(),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
    }
    with open(folder / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nsaved results and metadata.json to {folder}")


def plot_combined_from_folder(save_folder, title, out_file=None, max_d=None):
    # Figure 2: raw time vs d (left) and log-log with power-law fit (right), side by side
    folder = Path(save_folder)
    times_gibb_sampl = np.load(folder / "times_gibb_sampl.npy")
    times_ridge = np.load(folder / "times_ridge.npy")
    list_d = np.load(folder / "list_d.npy")
    alpha, lbd, R, nbr_trials = np.load(folder / "params.npy")

    if max_d is not None:
        keep = list_d <= max_d
        list_d = list_d[keep]
        times_gibb_sampl = times_gibb_sampl[keep]
        times_ridge = times_ridge[keep]

    mean_gibb = times_gibb_sampl.mean(axis=1)
    mean_ridge = times_ridge.mean(axis=1)
    std_gibb = times_gibb_sampl.std(axis=1)
    std_ridge = times_ridge.std(axis=1)

    log_d = np.log(list_d)
    log_gibb = np.log(mean_gibb)
    log_ridge = np.log(mean_ridge)
    # first-order (delta-method) propagation of std into log-space: d(ln x) ~= std(x) / x
    log_std_gibb = std_gibb / mean_gibb
    log_std_ridge = std_ridge / mean_ridge

    slope_gibb, intercept_gibb = np.polyfit(log_d, log_gibb, 1)
    slope_ridge, intercept_ridge = np.polyfit(log_d, log_ridge, 1)
    print(f"\nfitted slope (power-law exponent) gibb sampl: {slope_gibb:.4f}")
    print(f"fitted slope (power-law exponent) IterativeImputer(Ridge): {slope_ridge:.4f}")

    fig, (ax_top, ax_bottom) = plt.subplots(1, 2, figsize=(16, 6))

    ax_top.plot(list_d, mean_gibb, label="GSI-UD", marker="o", color="blue")
    ax_top.fill_between(list_d, mean_gibb - std_gibb, mean_gibb + std_gibb, alpha=0.3, color="blue")
    ax_top.plot(list_d, mean_ridge, label="ice + ridge", marker="*", color="green")
    ax_top.fill_between(list_d, mean_ridge - std_ridge, mean_ridge + std_ridge, alpha=0.3, color="green")
    ax_top.set_xlabel("d", fontsize=26)
    ax_top.set_ylabel("time (s)", fontsize=26)
    ax_top.tick_params(axis='both', labelsize=22)
    ax_top.grid()

    ax_bottom.plot(log_d, log_gibb, label="GSI-UD", marker="o", color="blue")
    ax_bottom.fill_between(log_d, log_gibb - log_std_gibb, log_gibb + log_std_gibb, alpha=0.3, color="blue")
    ax_bottom.plot(log_d, slope_gibb * log_d + intercept_gibb, color="blue", linestyle="--",
                    label=f"fit exponent GSI-UD: slope={slope_gibb:.2f}")
    ax_bottom.plot(log_d, log_ridge, label="ice + ridge", marker="*", color="green")
    ax_bottom.fill_between(log_d, log_ridge - log_std_ridge, log_ridge + log_std_ridge, alpha=0.3, color="green")
    ax_bottom.plot(log_d, slope_ridge * log_d + intercept_ridge, color="green", linestyle="--",
                    label=f"fit exponent ice + ridge: slope={slope_ridge:.2f}")
    ax_bottom.set_xlabel("log(d)", fontsize=26)
    ax_bottom.set_ylabel("log(time)", fontsize=26)
    ax_bottom.tick_params(axis='both', labelsize=22)
    ax_bottom.grid()

    # one shared legend under both panels; the log-log panel holds all four entries
    fig.legend(*ax_bottom.get_legend_handles_labels(), loc='lower center', ncol=2, fontsize=22, frameon=False)
    plt.tight_layout(rect=(0, 0.2, 1, 1))
    if out_file is not None:
        plt.savefig(out_file, dpi=150)
        print(f"saved plot to {out_file}")
    else:
        plt.show()


def plot_time_vs_nbr_missing(save_folder, list_m, out_file):
    # time vs number m of missing entries per column, d fixed (one sub-folder m<m> per value, written by the run function)
    folder = Path(save_folder)
    t_gibb = np.array([np.load(folder / f"m{m}" / "times_gibb_sampl.npy")[0] for m in list_m])  # (len(list_m), trials)
    t_ridge = np.array([np.load(folder / f"m{m}" / "times_ridge.npy")[0] for m in list_m])
    d, n = np.load(folder / f"m{list_m[0]}" / "list_d.npy")[0], np.load(folder / f"m{list_m[0]}" / "list_n.npy")[0]
    # on average 2m(1 - m/n) rows switch between seen and missing from one column to the next;
    # GSI-UD updates its inverse while this number is <= d^0.75 and re-inverts it above: red line
    m_star = n / 2 * (1 - np.sqrt(1 - 2 * d ** 0.75 / n))
    print(f"GSI-UD / ICE time ratio by m: {dict(zip(list_m, np.round(t_gibb.mean(1) / t_ridge.mean(1), 2).tolist()))}")

    # big fonts and no title, as Figure 2 (d, n, lambda, trials go in the caption)
    fig, ax = plt.subplots(figsize=(10, 7.5))
    for t, label, marker, color in [(t_gibb, "GSI-UD", "o", "blue"), (t_ridge, "ice + ridge", "*", "green")]:
        mean, std = t.mean(1), t.std(1)       # mean and shaded band of one std over trials, as in Figure 2
        ax.plot(list_m, mean, marker=marker, markersize=12, linewidth=2.5, color=color, label=label)
        ax.fill_between(list_m, mean - std, mean + std, alpha=0.3, color=color)
    ax.axvline(m_star, color="red", linestyle=":", linewidth=2.5, label=r"$2m(1 - m/n) = d^{0.75}$")
    ax.set_xscale("log")
    ax.set_xticks(list_m, [str(m) for m in list_m])
    ax.minorticks_off()
    ax.set_xlabel("missing entries per column m", fontsize=26)
    ax.set_ylabel("time (s)", fontsize=26)
    ax.tick_params(axis='both', labelsize=22)
    ax.grid()
    handles, labels = ax.get_legend_handles_labels()       # order: GSI-UD, ice + ridge, red line
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=22,
               frameon=False, handlelength=1.5, columnspacing=1.2)
    plt.tight_layout(rect=(0, 0.09, 1, 1))
    plt.savefig(out_file, dpi=150)
    print(f"saved plot to {out_file}")


if __name__ == "__main__":
    alpha = 1.15
    lbd = 1.0  # Fig. 2 used lbd = 10

    # Figure 2 with nbr_missing missing entries per column: n = round(alpha * d), d = 100..1200, 10 trials per d
    # list_d = list(range(100, 1201, 100))
    # nbr_missing = 10
    # save_folder = f"results/experiment_2_{nbr_missing}_missing_per_feature_alpha_sweep_100_1200_10trials"
    # run_multiple_missing_per_column_over_d_alpha(list_d, alpha, save_folder, nbr_missing=nbr_missing, nbr_trials=10, lbd=lbd)
    # plot_combined_from_folder(save_folder, "",
    #                           out_file=f"{save_folder}/runtime_vs_dimension_gibbs_vs_ridge_alpha_sweep_100_1200_10trials_GSI-UD.pdf")

    # d fixed, the number m of missing entries per column increases
    d = 400
    list_m = [1, 2, 5, 10, 20, 50, 100, 200]
    save_folder = f"results/experiment_2_nbr_missing_sweep_d{d}_lbd{lbd:g}_10trials_exact_woodbury"
    for m in list_m:
        run_multiple_missing_per_column_over_d_alpha([d], alpha, f"{save_folder}/m{m}", nbr_missing=m, nbr_trials=10, lbd=lbd)
    plot_time_vs_nbr_missing(save_folder, list_m, out_file=f"{save_folder}/time_vs_nbr_missing_d{d}.pdf")
