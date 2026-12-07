"""
Dreamer with a crash forecast, shared by the analysis and handover scripts.
Drives exactly like run_eval.py's DreamerPolicy; the forecast uses its own random numbers.
"""
import numpy as np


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

    def act(self, obs, with_forecast=True):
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
        return int(action.argmax(-1).item()), (self.forecast(action) if with_forecast else None)

    def took(self, action_index):
        """Another driver chose the action this step: Dreamer's memory must record
        the action that was really taken, not the one Dreamer wanted."""
        onehot = self.torch.zeros_like(self.state["prev_action"])
        onehot[0, action_index] = 1.0
        self.state["prev_action"] = onehot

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

    # ------------------------------------------------------------ used by the ensemble
    def _private_rng(self, seed):
        """Run code with its own random numbers, leaving the driving's random stream untouched."""
        torch = self.torch
        devices = [torch.cuda.current_device()] if self.device.startswith("cuda") else []
        ctx = torch.random.fork_rng(devices=devices)
        ctx.__enter__()
        torch.manual_seed(seed)
        return ctx

    def watch(self, obs, rng_seed):
        """Update this model's memory with the new observation, without driving.
        (Its own wish is ignored; call took() with the action really taken.)"""
        ctx = self._private_rng(rng_seed)
        try:
            self.act(obs, with_forecast=False)
        finally:
            ctx.__exit__(None, None, None)

    def onehot(self, action_index):
        v = self.torch.zeros_like(self.state["prev_action"])
        v[0, action_index] = 1.0
        return v

    def forecast_for(self, action_index):
        """Crash forecast if the given action is taken now (k steps, averaged over samples)."""
        return self.forecast(self.onehot(action_index))

    def predict_next(self, action_index, rng_seed):
        """This model's average prediction (over samples) of the next observation's 25 numbers,
        if the given action is taken now. Used for disagreement between models."""
        torch, a = self.torch, self.agent
        ctx = self._private_rng(rng_seed)
        try:
            with torch.no_grad():
                n = self.samples
                stoch = self.state["stoch"].expand(n, *self.state["stoch"].shape[1:]).clone()
                deter = self.state["deter"].expand(n, *self.state["deter"].shape[1:]).clone()
                act = self.onehot(action_index).expand(n, -1).clone()
                stoch, deter = a._frozen_rssm.img_step(stoch, deter, act)
                pred = a.decoder(stoch, deter)["vector"].mode()        # (n, 25), in observation units
                return pred.float().mean(0).cpu().numpy()
        finally:
            ctx.__exit__(None, None, None)