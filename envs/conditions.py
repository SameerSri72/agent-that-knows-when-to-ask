"""
One place that creates every environment used in the project.

Training happens on "normal" only. The unseen test conditions are fixed here
before any agent is tested on them, so they cannot be tuned to the results:
  dense       twice as many cars, packed twice as close
  aggressive  the other cars follow closer, brake and accelerate harder, and
              cut in more often (see envs/traffic.py for every changed setting)
"""
import gymnasium as gym
import highway_env  # noqa: F401  (importing registers the highway environments)

BASE_ENV = "highway-fast-v0"   # fast variant: fewer cars, coarser physics, trains much faster

# condition name -> settings that override the base environment's defaults
CONDITIONS = {
    "normal": {},                                                   # 20 cars, density 1, IDM drivers
    "dense": {"vehicles_count": 40, "vehicles_density": 2},
    "aggressive": {"other_vehicles_type": "envs.traffic.AggressiveDriver"},
}


def make_env(condition="normal", render_mode=None):
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition '{condition}'. Choose from: {list(CONDITIONS)}")
    return gym.make(BASE_ENV, render_mode=render_mode, config=CONDITIONS[condition])