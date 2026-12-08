"""
Compares the warning signals from `run_signals.py --mode analyze`, with 95% intervals.

For each traffic condition and driver: AUROC of every signal, and the difference between
pairs of signals (e.g. average - own), with a 95% interval from resampling whole episodes
(bootstrap). Resampling episodes, not steps, keeps the steps of one episode together.
"All drivers" pools the three drivers: each bootstrap sample resamples episodes within
every driver and averages the three differences.

Run from the repo's top folder:
    python -m eval.compare_signals                      # reads results/analysis/signals_steps.csv
    python -m eval.compare_signals --file <csv> --boot 2000
"""
import argparse
import itertools

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--file", default="results/analysis/signals_steps.csv")
parser.add_argument("--boot", type=int, default=2000)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

KEY = ["agent", "train_seed", "condition", "episode", "step"]
df = pd.read_csv(args.file)
n_before = len(df)
df = df.drop_duplicates(subset=KEY, keep="first")
if len(df) < n_before:
    print(f"Note: removed {n_before - len(df)} duplicated rows (the same run appended twice).")

signals = [s for s in ["own", "average", "disagree", "ttc"] if s in df.columns and df[s].notna().any()]
pairs = [p for p in [("average", "own"), ("own", "ttc"), ("average", "ttc"), ("own", "disagree")]
         if p[0] in signals and p[1] in signals]


def auroc(score, label):
    n_pos = int(label.sum())
    n_neg = len(label) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = pd.Series(score).rank().to_numpy()
    return (ranks[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def aurocs(g):
    lab = g["danger"].to_numpy(bool)
    return {s: auroc(g[s].to_numpy(), lab) for s in signals}


rng = np.random.default_rng(args.seed)
for cond, cdf in df.groupby("condition"):
    print(f"\n=== {cond} ===")
    groups = {d: g for d, g in cdf.groupby("train_seed")}
    by_ep = {d: dict(tuple(g.groupby("episode"))) for d, g in groups.items()}
    point = {d: aurocs(g) for d, g in groups.items()}

    # bootstrap: resample episodes within each driver
    boot = {d: [] for d in groups}
    for _ in range(args.boot):
        for d, eps in by_ep.items():
            keys = list(eps)
            pick = rng.choice(len(keys), len(keys))
            boot[d].append(aurocs(pd.concat([eps[keys[i]] for i in pick])))

    print(f"{'driver':<8}" + "".join(f"{s:>10}" for s in signals))
    for d in groups:
        print(f"{d!s:<8}" + "".join(f"{point[d][s]:10.3f}" for s in signals))

    print("\nDifference (95% interval)   " + "   ".join(f"{a} - {b}" for a, b in pairs))
    for d in list(groups) + ["all"]:
        cells = []
        for a, b in pairs:
            if d == "all":
                est = np.mean([point[x][a] - point[x][b] for x in groups])
                draws = np.mean([[r[a] - r[b] for r in boot[x]] for x in groups], axis=0)
            else:
                est = point[d][a] - point[d][b]
                draws = np.array([r[a] - r[b] for r in boot[d]])
            lo, hi = np.nanpercentile(draws, [2.5, 97.5])
            cells.append(f"{est:+.3f} ({lo:+.3f} to {hi:+.3f})")
        print(f"{('all drivers' if d == 'all' else 'driver ' + str(d)):<14}" + "   ".join(f"{c:<26}" for c in cells))