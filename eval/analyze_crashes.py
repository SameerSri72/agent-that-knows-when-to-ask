"""
Crash analysis: drive the same fixed test roads as run_eval.py and record every step.

For every agent it records the situation and decision at each step:
lane, speed, gap to the car ahead in the same lane, closing speed, action.
For each crash it records what the car hit (rear-end, hit from behind, side / lane change).

For Dreamer it also asks the world model, at every real step:
"starting from this exact situation, if I keep acting as I do, will I crash in the next K steps?"
It imagines K steps ahead several times (the world model is random), and averages
the predicted crash probability. This imagination uses its own random numbers,
so the car drives exactly as in run_eval.py.

Run from the repo's top folder, for example:
    python -m eval.analyze_crashes --agent dreamer --model ~/projects/r2dreamer/logdir/highway_dreamer_h5_seed0 --train-seed 0
    python -m eval.analyze_crashes --agent dqn --model models/dqn_seed0 --train-seed 0
Writes one row per step to results/analysis/steps.csv and prints a summary.
"""
import argparse
import os

import numpy as np
import pandas as pd

from envs.conditions import make_env

TEST_SEED_START = 10_000
ACTIONS = ["LANE_LEFT", "IDLE", "LANE_RIGHT", "FASTER", "SLOWER"]

parser = argparse.ArgumentParser()
parser.add_argument("--agent", required=True, choices=["random", "backup", "dqn", "ppo", "dreamer"])
parser.add_argument("--model", default=None)
parser.add_argument("--train-seed", type=int, default=-1)
parser.add_argument("--label", default=None, help="name stored in the CSV (default: the agent name)")
parser.add_argument("--r2dreamer", default="~/projects/r2dreamer")
parser.add_argument("--condition", default="normal")
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--k", type=int, default=5, help="steps Dreamer imagines ahead")
parser.add_argument("--samples", type=int, default=16, help="imagined futures per step (averaged)")
parser.add_argument("--out", default="results/analysis/steps.csv")
args = parser.parse_args()


# ---------------------------------------------------------------- agents
def load_sb3(agent, path):
    if agent == "dqn":
        from stable_baselines3 import DQN as Algo
    else:
        from stable_baselines3 import PPO as Algo
    # The baseline models were saved on Windows with numpy 2; this env has numpy 1.26.
    # numpy 1.26 cannot unpickle the saved spaces and schedules, so we hand them over
    # ourselves. Only the network weights (plain torch tensors) are read from the file,
    # so the driving is exactly the same.
    env = make_env()
    const = lambda _: 0.0
    custom = {"observation_space": env.observation_space, "action_space": env.action_space,
              "lr_schedule": const, "learning_rate": 0.0, "exploration_schedule": const,
              "clip_range": const, "clip_range_vf": None,
              # leftovers from training, not needed for driving
              "_last_obs": None, "_last_original_obs": None, "_last_episode_starts": None,
              "ep_info_buffer": None, "ep_success_buffer": None}
    env.close()
    model = Algo.load(path, device="cpu", custom_objects=custom)
    return lambda obs, env: int(model.predict(obs, deterministic=True)[0])


class DreamerAgent:
    """Same driving as run_eval.py's DreamerPolicy, plus a crash forecast at every step."""

    def __init__(self, run_dir, r2dreamer_dir, k, samples):
        import pathlib
        import sys

        import gymnasium
        import torch
        from omegaconf import OmegaConf
        from tensordict import TensorDict

        sys.path.insert(0, str(pathlib.Path(r2dreamer_dir).expanduser().resolve()))
        import hydra  # noqa: F401
        from dreamer import Dreamer

        run_dir = pathlib.Path(run_dir).expanduser()
        config = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
        config.model.compile = False
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        config.device = device
        config.model.device = device
        config.env.device = device
        obs_space = gymnasium.spaces.Dict({"vector": gymnasium.spaces.Box(-np.inf, np.inf, (25,), np.float32)})
        act_space = gymnasium.spaces.Box(0, 1, (5,), np.float32)
        act_space.discrete = True
        self.agent = Dreamer(config.model, obs_space, act_space).to(device)
        ckpt = torch.load(run_dir / "latest.pt", map_location=device, weights_only=False)
        self.agent.load_state_dict(ckpt["agent_state_dict"])
        self.agent.eval()
        self.horizon = int(config.model.horizon)
        self.k, self.samples = k, samples
        self.torch, self.TensorDict, self.device = torch, TensorDict, device

    def reset(self, seed):
        self.torch.manual_seed(seed)
        self.state = self.agent.get_initial_state(1)
        self.first = True
        self.forecast_seed = seed + 1_000_000   # separate random stream for the forecasts

    def act(self, obs):
        torch = self.torch
        flag = lambda v: torch.tensor([[v]], dtype=torch.bool, device=self.device)
        trans = self.TensorDict({
            "vector": torch.as_tensor(obs.reshape(1, -1), dtype=torch.float32, device=self.device),
            "is_first": flag(self.first),
            "is_last": flag(False),
            "is_terminal": flag(False),
        }, batch_size=(1,))
        self.first = False
        action, self.state = self.agent.act(trans, self.state, eval=True)
        return int(action.argmax(-1).item()), self.forecast(action)

    @staticmethod
    def _mean_prob(dist):
        return dist.mean if hasattr(dist, "mean") else dist.probs

    def forecast(self, action):
        """P(crash within the next k imagined steps), starting from the current real state and action."""
        torch, a = self.torch, self.agent
        devices = [torch.cuda.current_device()] if self.device.startswith("cuda") else []
        with torch.no_grad(), torch.random.fork_rng(devices=devices):   # does not touch the driving's random stream
            torch.manual_seed(self.forecast_seed)
            self.forecast_seed += 1
            n = self.samples
            stoch = self.state["stoch"].expand(n, *self.state["stoch"].shape[1:]).clone()
            deter = self.state["deter"].expand(n, *self.state["deter"].shape[1:]).clone()
            act = action.expand(n, *action.shape[1:]).clone()      # first step: the action actually taken
            survive = torch.ones(n, device=self.device)
            per_step = []
            for _ in range(self.k):
                stoch, deter = a._frozen_rssm.img_step(stoch, deter, act)
                feat = a._frozen_rssm.get_feat(stoch, deter)
                cont = self._mean_prob(a._frozen_cont(feat)).reshape(n).float().clamp(0, 1)
                survive = survive * cont
                per_step.append(1 - survive.mean().item())
                act = a._frozen_actor(feat).mode       # later steps: what the actor would do
                act = act() if callable(act) else act
            return per_step   # per_step[i] = P(crash within i+1 steps)


# ---------------------------------------------------------------- road facts
def situation(env):
    u = env.unwrapped
    ego = u.vehicle
    front, _ = u.road.neighbour_vehicles(ego, ego.lane_index)
    gap = closing = np.nan
    if front is not None:
        gap = float(ego.lane_distance_to(front)) - float(ego.LENGTH)
        closing = float(ego.speed - front.speed)
    changing = getattr(ego, "target_lane_index", ego.lane_index) != ego.lane_index
    return {
        "lane": int(ego.lane_index[2]),
        "speed_mps": float(ego.speed),
        "gap_ahead_m": gap,
        "closing_mps": closing,
        "changing_lane": bool(changing),
    }


def neighbours(env):
    """The cars directly in front of and behind the ego car, in its own lane."""
    u = env.unwrapped
    return u.road.neighbour_vehicles(u.vehicle, u.vehicle.lane_index)


def crash_type(env, front_before, rear_before):
    """What did the ego car hit? Compares the crashed car with the cars that were
    directly in front / behind just before the step. (Positions after the crash are
    not reliable: the impact pushes the two cars into and past each other.)"""
    u = env.unwrapped
    others = [v for v in u.road.vehicles if v is not u.vehicle and v.crashed]
    if not others:
        return "unknown"
    if front_before is not None and any(v is front_before for v in others):
        return "rear_end"            # ego drove into the car in front of it
    if rear_before is not None and any(v is rear_before for v in others):
        return "hit_from_behind"     # the car behind drove into the ego
    return "side_or_lane_change"     # a car in another lane (one of them was changing lane)


# ---------------------------------------------------------------- run
dreamer = None
if args.agent == "dreamer":
    dreamer = DreamerAgent(args.model, args.r2dreamer, args.k, args.samples)
elif args.agent in ("dqn", "ppo"):
    policy = load_sb3(args.agent, args.model)
elif args.agent == "backup":
    from eval.backup_driver import BackupDriver
    policy = BackupDriver()
label = args.label or (f"dreamer_h{dreamer.horizon}" if dreamer else args.agent)

env = make_env(args.condition)
rows = []
for ep in range(args.episodes):
    test_seed = TEST_SEED_START + ep
    obs, info = env.reset(seed=test_seed)
    env.action_space.seed(test_seed)
    if dreamer:
        dreamer.reset(test_seed)
    done = truncated = False
    step = 0
    while not (done or truncated):
        before = situation(env)
        front_before, rear_before = neighbours(env)
        if dreamer:
            action, risk = dreamer.act(obs)
        elif args.agent == "random":
            action, risk = env.action_space.sample(), None
        else:
            action, risk = policy(obs, env), None
        obs, reward, done, truncated, info = env.step(action)
        step += 1
        row = {
            "agent": label, "train_seed": args.train_seed, "condition": args.condition,
            "episode": ep, "test_seed": test_seed, "step": step,
            "action": ACTIONS[action], **before, "reward": float(reward),
            "crash_now": bool(info["crashed"]),
            "crash_type": crash_type(env, front_before, rear_before) if info["crashed"] else "",
        }
        for i in range(args.k):
            row[f"pred_crash_{i + 1}"] = risk[i] if risk else np.nan
        rows.append(row)
env.close()

df = pd.DataFrame(rows)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
df.to_csv(args.out, mode="a", header=not os.path.exists(args.out), index=False)

# ---------------------------------------------------------------- summary
crash_eps = df[df.crash_now]
n_crash = len(crash_eps)
print(f"\n{label} (train seed {args.train_seed}) on '{args.condition}': {args.episodes} episodes, {n_crash} crashes")
if n_crash:
    print("\nCrash types:")
    print(crash_eps.crash_type.value_counts().to_string())

    # steps-before-crash: 1 = the step that crashed, 2 = the one before, ...
    last = df.groupby("episode").step.transform("max")
    df["steps_to_end"] = last - df.step + 1
    crashed_ep = df.groupby("episode").crash_now.transform("any")
    before = df[crashed_ep & (df.steps_to_end <= 5)]
    print("\nIn the 5 steps before each crash (1 = crash step):")
    print(before.groupby("steps_to_end").agg(
        gap_m=("gap_ahead_m", "mean"), closing_mps=("closing_mps", "mean"),
        speed=("speed_mps", "mean")).round(1).to_string())
    print("\nActions in those 5 steps:")
    print((before.action.value_counts(normalize=True) * 100).round(0).astype(int).astype(str).add("%").to_string())

if dreamer:
    k = args.k
    df["crash_within_k"] = False
    for ep, g in df.groupby("episode"):
        if g.crash_now.any():
            end = g.step.max()
            df.loc[g.index, "crash_within_k"] = (end - g.step) < k
    col = f"pred_crash_{k}"
    danger, safe = df[df.crash_within_k], df[~df.crash_within_k]
    print(f"\nDreamer's own forecast: P(crash within {k} steps), averaged")
    print(f"  steps that really were <= {k} steps before a crash : {danger[col].mean():.3f}  ({len(danger)} steps)")
    print(f"  all other steps                                   : {safe[col].mean():.3f}  ({len(safe)} steps)")
    if len(danger) and len(safe):
        # AUROC: chance that a random danger step gets a higher forecast than a random other step
        ranks = df[col].rank()   # ties get the average rank
        n_pos, n_neg = len(danger), len(safe)
        auc = (ranks[df.crash_within_k].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        print(f"  AUROC (0.5 = forecast says nothing, 1.0 = perfect warning): {auc:.2f}")
print(f"\nAppended {len(df)} step rows to {args.out}")