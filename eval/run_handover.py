"""
Dreamer + handover: Dreamer drives, and when it asks for help, the backup driver
drives that step. Same 100 fixed test roads as run_eval.py.

Ways of asking (each is one "mode"):
  never     Dreamer always drives. Must equal run_eval.py exactly (a check).
  forecast  Ask when Dreamer's own forecast P(crash within k steps) is above a threshold.
  random    Ask at random, as often as the forecast asked at that threshold.
            This is the control: if the forecast is useful, it must beat random asking
            at the same amount of help.

--hold N: once it asks, the backup keeps control for N steps (default 1).

Run from the repo's top folder, for example:
    python -m eval.run_handover --model ~/projects/r2dreamer/logdir/highway_dreamer_h5_seed0 --train-seed 0
Writes one row per episode to results/handover.csv and prints a summary.
"""
import argparse
import math
import os

import numpy as np
import pandas as pd

from envs.conditions import make_env
from eval.backup_driver import BackupDriver
from eval.dreamer_agent import DreamerAgent

TEST_SEED_START = 10_000

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, help="Dreamer run folder")
parser.add_argument("--train-seed", type=int, default=-1)
parser.add_argument("--r2dreamer", default="~/projects/r2dreamer")
parser.add_argument("--thresholds", default="0.05,0.1,0.2,0.4")
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--k", type=int, default=5, help="steps Dreamer imagines ahead")
parser.add_argument("--samples", type=int, default=16, help="imagined futures per step (averaged)")
parser.add_argument("--hold", type=int, default=1,
                    help="once Dreamer asks, the backup keeps control for this many steps (1 = just that step)")
parser.add_argument("--condition", default="normal")
parser.add_argument("--out", default="results/handover.csv")
args = parser.parse_args()


def wilson_interval(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


dreamer = DreamerAgent(args.model, args.r2dreamer, args.k, args.samples)
backup = BackupDriver()
label = f"dreamer_h{dreamer.horizon}"
env = make_env(args.condition)


def run(mode, threshold=None, start_rate=None):
    """start_rate (random mode): chance of starting a handover at a step where Dreamer is
    driving, copied from the forecast run, so both get the same amount of help."""
    rows, starts, free_steps = [], 0, 0
    for ep in range(args.episodes):
        test_seed = TEST_SEED_START + ep
        obs, info = env.reset(seed=test_seed)
        env.action_space.seed(test_seed)
        dreamer.reset(test_seed)
        coin = np.random.default_rng(test_seed + 2_000_000)   # random asking: its own random numbers
        x_start = float(env.unwrapped.vehicle.position[0])
        done = truncated = False
        total, steps, asks, speeds = 0.0, 0, 0, []
        hold_left = 0
        while not (done or truncated):
            holding = hold_left > 0
            # Dreamer always sees the road (keeps its memory up to date), even when not driving
            want, risk = dreamer.act(obs, with_forecast=(mode == "forecast" and not holding))
            if holding:
                ask = True
                hold_left -= 1
            else:
                free_steps += 1
                if mode == "forecast":
                    ask = risk[args.k - 1] > threshold
                elif mode == "random":
                    ask = coin.random() < start_rate
                else:
                    ask = False
                if ask:
                    starts += 1
                    hold_left = args.hold - 1
            action = want
            if ask:
                asks += 1
                action = backup(obs, env)
                if action != want:
                    dreamer.took(action)
            obs, reward, done, truncated, info = env.step(action)
            total += reward
            steps += 1
            speeds.append(float(env.unwrapped.vehicle.speed))
        rows.append({
            "agent": label, "train_seed": args.train_seed, "condition": args.condition,
            "mode": mode, "threshold": np.nan if threshold is None else threshold,
            "hold": args.hold, "start_rate": np.nan if start_rate is None else start_rate,
            "episode": ep, "test_seed": test_seed, "crashed": bool(info["crashed"]),
            "return": total, "steps": steps, "help_requests": asks,
            "distance_m": float(env.unwrapped.vehicle.position[0]) - x_start,
            "mean_speed_mps": float(np.mean(speeds)),
        })
    df = pd.DataFrame(rows)
    rate = df.help_requests.sum() / df.steps.sum()
    start = starts / max(free_steps, 1)
    k = int(df.crashed.sum())
    lo, hi = wilson_interval(k, len(df))
    lo = max(0.0, lo)
    if mode == "never":
        name = "never ask"
    elif mode == "forecast":
        name = f"forecast > {threshold}"
    else:
        name = "random (same help)"
    print(f"  {name:<22} crash {k / len(df):5.0%} ({lo:.0%}-{hi:.0%})   asks {rate:6.1%} of steps   "
          f"return {df['return'].mean():5.2f}   speed {df.mean_speed_mps.mean():4.1f} m/s", flush=True)
    return df, start


print(f"\n{label} (train seed {args.train_seed}) on '{args.condition}', {args.episodes} episodes, "
      f"backup keeps control {args.hold} step(s) per request")
results = []
df, _ = run("never")
results.append(df)
for t in [float(x) for x in args.thresholds.split(",")]:
    df, start = run("forecast", threshold=t)
    results.append(df)
    df, _ = run("random", threshold=t, start_rate=start)
    results.append(df)
env.close()

out = pd.concat(results)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
out.to_csv(args.out, mode="a", header=not os.path.exists(args.out), index=False)
print(f"\nAppended {len(out)} rows to {args.out}")