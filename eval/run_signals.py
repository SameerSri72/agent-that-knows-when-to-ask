"""
Three warning signals for "when should Dreamer ask for help?", computed with several
trained Dreamer models (an ensemble). One model drives; all of them watch the same road.

  own        the driving model's own forecast: P(crash within k steps)
  average    the average of all models' crash forecasts
  disagree   how much the models disagree about the next observation:
             each model predicts the next second's 25 numbers (averaged over its own
             random samples); we take the variance across models of each number, then
             the average over the 25 numbers.
  ttc        hand-written baseline, no learning: 1 / time-to-collision with the car
             directly ahead in our lane = closing speed / gap (0 when not closing).
             Uses only what the agent's observation also contains.
The three model signals judge the action the driving model wants to take.

Help that lasts: when the backup drives it may set a slower speed target (also below
20 m/s). highway-env keeps that target while Dreamer then chooses IDLE or a lane change,
until Dreamer presses FASTER or SLOWER. Each episode therefore also counts
  carry_steps     steps Dreamer drove while the speed target was last set by the backup
  below20_steps   of those, steps with a target below 20 m/s (a speed Dreamer cannot choose)

Two modes:
  analyze   no asking. Records all three signals at every step and reports, for each,
            how well it warns before crashes (AUROC), like analyze_crashes.py.
  handover  for each signal and each ask rate (5%, 10%, 20% of steps): ask when the signal
            is above a threshold; the backup driver drives that step. Thresholds are set
            on separate practice roads, so that each signal asks for about that share of
            steps. Each run has a random-asking control with the same amount of help.

Run from the repo's top folder, for example:
    M=~/projects/r2dreamer/logdir/highway_dreamer_h5
    python -m eval.run_signals --mode analyze --models ${M}_seed0,${M}_seed1,${M}_seed2 --driver 0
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
PRACTICE_SEED_START = 30_000      # used only to set thresholds; never the test roads
SIGNALS = ["own", "average", "disagree", "ttc"]

parser = argparse.ArgumentParser()
parser.add_argument("--mode", required=True, choices=["analyze", "handover"])
parser.add_argument("--models", required=True, help="comma-separated Dreamer run folders")
parser.add_argument("--driver", type=int, default=0, help="which of --models drives (0 = the first)")
parser.add_argument("--train-seed", type=int, default=None, help="label for the driver (default: --driver)")
parser.add_argument("--r2dreamer", default="~/projects/r2dreamer")
parser.add_argument("--condition", default="normal")
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--ask-rates", default="0.05,0.1,0.2")
parser.add_argument("--signals", default=",".join(SIGNALS))
parser.add_argument("--calib-episodes", type=int, default=20)
parser.add_argument("--k", type=int, default=5, help="steps imagined ahead for crash forecasts")
parser.add_argument("--samples", type=int, default=16, help="imagined samples per model and step")
parser.add_argument("--out", default=None)
args = parser.parse_args()
train_seed = args.driver if args.train_seed is None else args.train_seed

paths = args.models.split(",")
models = [DreamerAgent(p, args.r2dreamer, args.k, args.samples) for p in paths]
driver = models[args.driver]
watchers = [m for i, m in enumerate(models) if i != args.driver]
backup = BackupDriver()
label = f"dreamer_h{driver.horizon}"
env = make_env(args.condition)


def wilson_interval(k, n, z=1.96):
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, centre - half), centre + half


def auroc(score, label_):
    score, label_ = pd.Series(score).reset_index(drop=True), pd.Series(label_).reset_index(drop=True)
    n_pos, n_neg = int(label_.sum()), int((~label_).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = score.rank()
    return float((ranks[label_].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def inv_time_to_collision():
    """closing speed / gap to the car directly ahead in our lane; 0 if not closing or no car."""
    u = env.unwrapped
    ego = u.vehicle
    front, _ = u.road.neighbour_vehicles(ego, ego.lane_index)
    if front is None:
        return 0.0
    gap = max(float(ego.lane_distance_to(front)) - float(ego.LENGTH), 0.1)
    closing = float(ego.speed - front.speed)
    return closing / gap if closing > 0 else 0.0


def compute_signals(want, own_risk, need, test_seed, step):
    """The requested signals for this step, judging the action the driver wants."""
    out = {}
    if "ttc" in need:
        out["ttc"] = inv_time_to_collision()
    if "own" in need:
        out["own"] = own_risk
    if "average" in need:
        risks = [own_risk] + [w.forecast_for(want)[args.k - 1] for w in watchers]
        out["average"] = float(np.mean(risks))
    if "disagree" in need:
        preds = [m.predict_next(want, rng_seed=7_000_000 + test_seed * 1000 + step * 10 + i)
                 for i, m in enumerate(models)]
        out["disagree"] = float(np.var(np.stack(preds), axis=0).mean())
    return out


def episode(test_seed, need, rule):
    """Drive one road. need: signals to compute each step.
    rule(signals, coin) -> True to ask for help this step."""
    obs, info = env.reset(seed=test_seed)
    env.action_space.seed(test_seed)
    for m in models:
        m.reset(test_seed)
    coin = np.random.default_rng(test_seed + 2_000_000)
    use_watchers = bool({"average", "disagree"} & set(need))
    x_start = float(env.unwrapped.vehicle.position[0])
    done = truncated = False
    step, total, asks, speeds, records = 0, 0.0, 0, [], []
    carry, below20, target_by_backup = 0, 0, False
    drivers = []                                   # who drove each second: "dreamer" or "backup"
    front_before = rear_before = None
    while not (done or truncated):
        want, risk = driver.act(obs, with_forecast="own" in need or "average" in need)
        own_risk = risk[args.k - 1] if risk else None
        if use_watchers:
            for i, w in enumerate(watchers):
                w.watch(obs, rng_seed=9_000_000 + test_seed * 1000 + step * 10 + i)
        sig = compute_signals(want, own_risk, need, test_seed, step)
        action = want
        rule_hit = rule(sig, coin)
        if rule_hit:
            asks += 1
            action = backup(obs, env)
            if action != want:
                driver.took(action)
            if action == 1:                        # backup's IDLE = it set the speed target itself
                target_by_backup = True
        else:
            if action in (3, 4):                   # Dreamer's FASTER / SLOWER replaces the target
                target_by_backup = False
            if target_by_backup:
                carry += 1
                if env.unwrapped.vehicle.target_speed < 19.99:
                    below20 += 1
        if use_watchers:
            for w in watchers:
                w.took(action)
        drivers.append("backup" if rule_hit else "dreamer")
        u = env.unwrapped
        front_before, rear_before = u.road.neighbour_vehicles(u.vehicle, u.vehicle.lane_index)
        speed_before = float(u.vehicle.speed)
        obs, reward, done, truncated, info = env.step(action)
        step += 1
        total += reward
        speeds.append(float(env.unwrapped.vehicle.speed))
        records.append({"step": step, "crash_now": bool(info["crashed"]), **sig})
    crash_type, last3 = "", ""
    if info["crashed"]:
        u = env.unwrapped
        others = [v for v in u.road.vehicles if v is not u.vehicle and v.crashed]
        if any(v is front_before for v in others):
            crash_type = "rear_end"            # we drove into the car ahead
        elif any(v is rear_before for v in others):
            crash_type = "hit_from_behind"     # the car behind drove into us
        else:
            crash_type = "side_or_lane_change"
        last3 = ",".join(drivers[-3:])          # who drove the last 3 seconds, oldest first
    summary = {"crashed": bool(info["crashed"]), "return": total, "steps": step, "help_requests": asks,
               "crash_type": crash_type, "drivers_last3": last3,
               "speed_before_crash_mps": speed_before if info["crashed"] else np.nan,
               "carry_steps": carry, "below20_steps": below20,
               "distance_m": float(env.unwrapped.vehicle.position[0]) - x_start,
               "mean_speed_mps": float(np.mean(speeds))}
    return summary, records


def steps_table(seeds, need):
    rows = []
    for ep, s in enumerate(seeds):
        summary, records = episode(s, need, rule=lambda sig, coin: False)
        for r in records:
            rows.append({"episode": ep, "test_seed": s, "crashed_ep": summary["crashed"], **r})
    df = pd.DataFrame(rows)
    last = df.groupby("episode").step.transform("max")
    df["danger"] = df.crashed_ep & (last - df.step + 1 <= args.k)   # within k steps before a crash
    return df


signals = args.signals.split(",")
print(f"\n{label} driver = model {args.driver} (train seed {train_seed}), watched by {len(models)} models, "
      f"on '{args.condition}', {args.episodes} episodes")

if args.mode == "analyze":
    df = steps_table([TEST_SEED_START + e for e in range(args.episodes)], signals)
    n_crash = int(df.groupby("episode").crashed_ep.first().sum())
    print(f"  crashes: {n_crash}/{args.episodes}   (same driving as run_eval.py)")
    print(f"  {'signal':<10}{'AUROC':>7}   mean in danger steps   mean in other steps")
    for s in signals:
        print(f"  {s:<10}{auroc(df[s], df.danger):7.2f}   {df[df.danger][s].mean():20.4f}   "
              f"{df[~df.danger][s].mean():19.4f}")
    df.insert(0, "condition", args.condition)
    df.insert(0, "train_seed", train_seed)
    df.insert(0, "agent", label)
    out = args.out or "results/analysis/signals_steps.csv"

else:
    rates = [float(r) for r in args.ask_rates.split(",")]
    calib = steps_table([PRACTICE_SEED_START + e for e in range(args.calib_episodes)], signals)
    thresholds = {s: {r: float(calib[s].quantile(1 - r)) for r in rates} for s in signals}
    test_seeds = [TEST_SEED_START + e for e in range(args.episodes)]
    rows = []

    def run(mode, signal=None, rate=None, threshold=None, start_rate=None):
        eps = []
        for ep, s in enumerate(test_seeds):
            if mode == "signal":
                summary, _ = episode(s, [signal], rule=lambda sig, coin: sig[signal] > threshold)
            elif mode == "random":
                summary, _ = episode(s, [], rule=lambda sig, coin: coin.random() < start_rate)
            else:
                summary, _ = episode(s, [], rule=lambda sig, coin: False)
            eps.append({"agent": label, "train_seed": train_seed, "condition": args.condition,
                        "n_models": len(models), "mode": mode, "signal": signal or "",
                        "ask_rate_target": rate if rate is not None else np.nan,
                        "threshold": threshold if threshold is not None else np.nan,
                        "episode": ep, "test_seed": s, **summary})
        df = pd.DataFrame(eps)
        help_rate = df.help_requests.sum() / df.steps.sum()
        carry_rate = df.carry_steps.sum() / df.steps.sum()
        k = int(df.crashed.sum())
        lo, hi = wilson_interval(k, len(df))
        if mode == "never":
            name = "never ask"
        elif mode == "signal":
            name = f"{signal} ({rate:.0%})"
        else:
            name = "  random (same help)"
        print(f"  {name:<22} crash {k / len(df):5.0%} ({lo:.0%}-{hi:.0%})   asks {help_rate:6.1%}   "
              f"+ backup speed still set {carry_rate:5.1%} of steps   "
              f"return {df['return'].mean():5.2f}   speed {df.mean_speed_mps.mean():4.1f} m/s", flush=True)
        c = df[df.crashed]
        if len(c):
            types = ", ".join(f"{t} {n}" for t, n in c.crash_type.value_counts().items())
            backup_last = int(c.drivers_last3.str.contains("backup").sum())
            print(f"      crash types: {types};  backup drove in the last 3 s of {backup_last}/{len(c)} crashes;"
                  f"  mean speed before crash {c.speed_before_crash_mps.mean():.1f} m/s", flush=True)
        rows.append(df)
        return help_rate

    run("never")
    for s in signals:
        for r in rates:
            got = run("signal", signal=s, rate=r, threshold=thresholds[s][r])
            run("random", signal=s, rate=r, start_rate=got)
    df = pd.concat(rows)
    out = args.out or "results/signals_handover.csv"

env.close()
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
df.to_csv(out, mode="a", header=not os.path.exists(out), index=False)
print(f"\nAppended {len(df)} rows to {out}")