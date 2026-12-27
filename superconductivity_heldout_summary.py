"""GSI-UD against ICE on the saved repetitions: mean difference, paired t interval, exact sign-flip test (all 2^n sign patterns)."""
import glob, itertools, json, sys
import numpy as np, pandas as pd
from scipy import stats
df = pd.DataFrame([json.loads(str(np.load(f)['row'])) for f in sorted(glob.glob(sys.argv[1] + '/p*_rep*.npz'))]).sort_values(['p', 'rep'])
df.to_csv(sys.argv[1] + '/results.csv', index=False)
for m in ['gsi', 'ice', 'col_mean']: df[m] = 1e3 * (df['ed_' + m] - df.ed_complete)
for p, g in df.groupby('p'):
    x = (g.gsi - g.ice).to_numpy(); n = len(x); se = x.std(ddof=1) / np.sqrt(n); h = stats.t.ppf(.975, n - 1) * se
    flips = np.abs(np.array(list(itertools.product([1, -1], repeat=n))) @ x) / n
    print(f'p={p} n={n}: GSI {g.gsi.mean():.2f} ICE {g.ice.mean():.2f} col mean {g.col_mean.mean():.0f} | GSI-ICE {x.mean():.3f}, 95% [{x.mean() - h:.3f}, {x.mean() + h:.3f}] = '
          f'{100 * x.mean() / g.ice.mean():.1f}% of ICE | t-test p {stats.ttest_1samp(x, 0).pvalue:.4f}, sign-flip p {(flips >= abs(x.mean()) - 1e-12).mean():.4f} | GSI worse in {(x > 0).sum()} | '
          f'lambda/n {g.lambda_over_n.value_counts().to_dict()} | rmse {g.rmse_gsi.mean():.3f} {g.rmse_ice.mean():.3f}'); print('   differences', np.sort(x).round(2))
