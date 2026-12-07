"""
Evaluate any agent on fixed test roads and append one row per episode to a CSV.

Run from the repo's top folder, for example:
    python -m eval.run_eval --agent random
    python -m eval.run_eval --agent dqn --model models/dqn_seed0 --train-seed 0
    python -m eval.run_eval --agent ppo --model models/ppo_seed0 --train-seed 0 --gif assets/ppo.gif
    python -m eval.run_eval --agent dreamer --model ~/projects/r2dreamer/logdir/highway_dreamer_seed0 --train-seed 0

Every agent faces the SAME test roads (test seeds 10000, 10001, ...),
which are never used in training. Results go to results/eval.csv.
"""
import argparse
import math
import os

import numpy as np
import pandas as pd

from envs.conditions import make_env

TEST_SEED_START = 10_000

parser = argparse.ArgumentParser()
parser.add_argument("--agent", required=True, choices=["random", "backup", "dqn", "ppo", "dreamer"])
parser.add_argument("--model", default=None,
                    help="path to a saved model (not needed for random); for dreamer, the run's log folder")
parser.add_argument("--r2dreamer", default="~/projects/r2dreamer", help="r2dreamer folder (dreamer only)")
parser.add_argument("--train-seed", type=int, default=-1, help="which training run this model came from")
parser.add_argument("--condition", default="normal")
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--out", default="results/eval.csv")
parser.add_argument("--gif", default=None, help="save one test episode as a GIF")
parser.add_argument("--gif-episode", type=int, default=0, help="which test episode the GIF shows (default 0)")
args = parser.parse_args()


def load_policy(agent, model_path):
    """Returns (policy function, number of training steps the model was trained for)."""
    if agent == "random":
        return (lambda obs, env: env.action_space.sample()), 0
    if agent == "backup":                      # rule-based backup driver (no training)
        from eval.backup_driver import BackupDriver
        return BackupDriver(), 0
    if model_path is None:
        raise ValueError("--model is required for trained agents")
    if agent == "dreamer":
        policy = DreamerPolicy(model_path, args.r2dreamer)
        return policy, policy.train_steps
    # Models saved with numpy 2 (Windows) cannot unpickle their spaces/schedules under
    # numpy 1.26 (WSL), so we hand those over ourselves; only the network weights are read.
    env = make_env()
    const = lambda _: 0.0
    custom = {"observation_space": env.observation_space, "action_space": env.action_space,
              "lr_schedule": const, "learning_rate": 0.0, "exploration_schedule": const,
              "clip_range": const, "clip_range_vf": None,
              "_last_obs": None, "_last_original_obs": None, "_last_episode_starts": None,
              "ep_info_buffer": None, "ep_success_buffer": None}
    env.close()
    if agent == "dqn":
        from stable_baselines3 import DQN
        model = DQN.load(model_path, device="cpu", custom_objects=custom)
    else:
        from stable_baselines3 import PPO
        model = PPO.load(model_path, device="cpu", custom_objects=custom)
    policy = lambda obs, env: int(model.predict(obs, deterministic=True)[0])
    return policy, int(model.num_timesteps)   # SB3 stores how many steps the model was trained for


class DreamerPolicy:
    """Drives with a trained r2dreamer (DreamerV3) agent.

    Unlike DQN/PPO, Dreamer has memory: its state (h, z) carries information from
    earlier steps, so it must be reset at the start of every episode (reset()).
    Actions are the actor's most likely action, as for DQN and PPO. The world model
    still samples the uncertain part z of its state at each step, so reset() seeds
    that randomness with the test road's seed: each road always plays out the same way.
    """

    def __init__(self, run_dir, r2dreamer_dir):
        import pathlib
        import sys

        import torch
        from omegaconf import OmegaConf
        from tensordict import TensorDict

        sys.path.insert(0, str(pathlib.Path(r2dreamer_dir).expanduser().resolve()))
        import hydra  # noqa: F401  (registers the resolvers used in the saved config)
        import gymnasium
        from dreamer import Dreamer

        run_dir = pathlib.Path(run_dir).expanduser()
        config = OmegaConf.load(run_dir / ".hydra" / "config.yaml")   # the exact settings used in training
        config.model.compile = False                  # compiling only speeds up training
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        config.device = device
        config.model.device = device
        config.env.device = device

        # Build the agent with the same observation/action spaces as in training
        # (those of dreamer/highway.patch's wrapper: 25 numbers in, one-hot over 5 actions out).
        # Built directly because r2dreamer's "envs" folder has the same name as this repo's.
        obs_space = gymnasium.spaces.Dict({"vector": gymnasium.spaces.Box(-np.inf, np.inf, (25,), np.float32)})
        act_space = gymnasium.spaces.Box(0, 1, (5,), np.float32)
        act_space.discrete = True
        self.agent = Dreamer(config.model, obs_space, act_space).to(device)
        checkpoint = torch.load(run_dir / "latest.pt", map_location=device, weights_only=False)
        self.agent.load_state_dict(checkpoint["agent_state_dict"])
        self.agent.eval()

        self.train_steps = int(float(config.env.steps))
        self._torch, self._TensorDict, self._device = torch, TensorDict, device

    def reset(self, seed):
        self._torch.manual_seed(seed)
        self._state = self.agent.get_initial_state(1)
        self._first = True

    def __call__(self, obs, env):
        torch = self._torch
        flag = lambda value: torch.tensor([[value]], dtype=torch.bool, device=self._device)
        trans = self._TensorDict({
            "vector": torch.as_tensor(obs.reshape(1, -1), dtype=torch.float32, device=self._device),
            "is_first": flag(self._first),
            "is_last": flag(False),
            "is_terminal": flag(False),
        }, batch_size=(1,))
        self._first = False
        action, self._state = self.agent.act(trans, self._state, eval=True)
        return int(action.argmax(-1).item())


def wilson_interval(k, n, z=1.96):
    """95% confidence interval for a rate k/n (works well even near 0% or 100%)."""
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


policy, train_steps = load_policy(args.agent, args.model)
env = make_env(args.condition, render_mode="rgb_array" if args.gif else None)

rows, frames = [], []
for ep in range(args.episodes):
    test_seed = TEST_SEED_START + ep
    obs, info = env.reset(seed=test_seed)
    env.action_space.seed(test_seed)   # makes random actions repeatable too
    if hasattr(policy, "reset"):       # agents with memory (Dreamer) start each episode fresh
        policy.reset(test_seed)
    ego = env.unwrapped.vehicle
    x_start = float(ego.position[0])
    done = truncated = False
    total_reward, steps, speeds = 0.0, 0, []

    while not (done or truncated):
        action = policy(obs, env)
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        speeds.append(float(env.unwrapped.vehicle.speed))
        if args.gif and ep == args.gif_episode:
            frames.append(env.render())

    rows.append({
        "agent": args.agent,
        "model": args.model or "none",
        "train_steps": train_steps,
        "train_seed": args.train_seed,
        "condition": args.condition,
        "episode": ep,
        "test_seed": test_seed,
        "crashed": bool(info["crashed"]),
        "return": total_reward,
        "steps": steps,
        "distance_m": float(env.unwrapped.vehicle.position[0]) - x_start,
        "mean_speed_mps": float(np.mean(speeds)),
        "help_requests": 0,          # used from Week 5 (deferral)
    })
env.close()

df = pd.DataFrame(rows)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
df.to_csv(args.out, mode="a", header=not os.path.exists(args.out), index=False)

if args.gif:
    import imageio
    os.makedirs(os.path.dirname(args.gif), exist_ok=True)
    imageio.mimsave(args.gif, frames, duration=0.3)

k, n = int(df["crashed"].sum()), len(df)
lo, hi = wilson_interval(k, n)
print(f"\n{args.agent} (train seed {args.train_seed}, {train_steps} training steps) on '{args.condition}', {n} episodes")
print(f"  crash rate   : {k / n:.0%}   (95% CI {lo:.0%} to {hi:.0%})")
print(f"  return       : {df['return'].mean():.2f} ± {df['return'].std():.2f}")
print(f"  distance     : {df['distance_m'].mean():.0f} m on average")
print(f"  mean speed   : {df['mean_speed_mps'].mean():.1f} m/s")
print(f"Appended {n} rows to {args.out}")