# An Agent That Knows When to Ask

**Can an autonomous agent recognise when it is in danger, and hand control to a human at those moments?**

This project studies that question in a driving simulator, with a world-model agent (DreamerV3). It is a small, ongoing research project.

## Motivation

I build an LLM-based agent that designs Piping and Instrumentation Diagrams (P&IDs) for chemical plants. A key question for that agent is when to decide on its own and when to ask the engineer. Engineering design gives slow and expensive feedback, so the question is hard to study there directly.

A driving simulator gives fast, measurable feedback on every decision (did the car crash or not?). This project uses it to develop and test an "ask when in danger" method, which I then plan to bring back to the P&ID agent.

## Summary of findings

1. **Why the agents crash.** Almost all crashes are rear-ends: braking too late at high speed, or getting stuck behind a slower car (our car cannot drive slower than 20 m/s; only a lane change helps).
2. **Dreamer's world model sees many crashes coming.** Its own crash forecast is clearly higher in the seconds before a crash (AUROC 0.73–0.84), but its driving policy reacts too late.
3. **Asking for help works.** When Dreamer hands control to a careful backup driver whenever its own forecast signals danger, crashes drop from about 61% to 35% on average (asking at about 18% of steps; 22% for the best seed), and it beats asking at random (same amount of help) by 8–9 crashes per 100 roads.
4. **Several world models warn better than one.** Averaging the crash forecasts of 3 independently trained world models gives a better warning than the driving model alone in all 6 tests, most clearly on traffic the models never saw.
5. **Disagreement between models is a weak warning** (AUROC 0.58–0.68): models trained the same way tend to agree even when they are wrong.

Limits: 3 training runs per agent, a rule-based backup driver standing in for a human, one simulator, and the two "unseen" traffic types turned out to be either nearly impossible (dense) or easier (aggressive) rather than a fair harder test. Details below.

## Setup of the study

- **Environment:** [`highway-env`](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0`: 3 lanes, 20 other cars, one decision per second, 30-second episodes. Actions: change lane left/right, keep, faster, slower. Our car's speed can be 20, 25 or 30 m/s.
- **Agents:** DQN and PPO (Stable-Baselines3) and DreamerV3 ([r2dreamer](https://github.com/NM512/r2dreamer) implementation, see [`dreamer/`](dreamer/)). All trained for 50,000 steps with 3 seeds and the same discount (γ = 0.8, i.e. Dreamer `model.horizon=5`).
- **Testing:** every agent drives the same 100 fixed test roads (test seeds 10000–10099, never used in training).
- **Backup driver** ([`eval/backup_driver.py`](eval/backup_driver.py)): a rule-based driver standing in for a human who takes over. It reads the true positions, changes lane when the next lane is clearly free, and otherwise brakes with the IDM car-following model (it may slow below 20 m/s, like a human). Its rules were set on separate practice roads, never on the test roads.

## Results

### 1. How the agents drive (normal traffic, no asking)

Mean across 3 seeds (spread across seeds in brackets).

| Agent | Crash rate | Return | Distance (m) | Speed (m/s) |
|---|---|---|---|---|
| Random (1 run) | 97% | 6.86 | 224 | 24.1 |
| DQN | 40% (22–52%) | 22.60 | 693 | 27.5 |
| PPO | 25% (14–32%) | 21.25 | 611 | 22.5 |
| Dreamer (γ = 0.8) | 61% (58–64%) | 17.01 | 501 | 23.6 |
| Backup driver (rules, no training) | 0% | 21.85 | 626 | 20.8 |

With the same discount as the baselines, Dreamer crashes more than DQN and PPO. (With its default discount, γ ≈ 0.997, one Dreamer run crashed only 4%, but drove at the minimum speed of 20 m/s.) The backup driver is safest, but it has an advantage the agents do not: it sees true positions and may brake below 20 m/s. It plays the role of the human, not a competitor.

### 2. Why they crash

Crash analysis of all test episodes ([`eval/analyze_crashes.py`](eval/analyze_crashes.py)):

| Kind of crash | DQN (119 crashes, 3 seeds) | Dreamer (122, seeds 0–1) | PPO (74, 3 seeds) |
|---|---|---|---|
| Stuck at 20 m/s behind a slower car (braking cannot help, only a lane change) | 6% | 47% | 70% |
| Rear-end while faster than 20 m/s (braking earlier would help) | 75% | 48% | 27% |
| Side / lane-change crash | 19% | 5% | 3% |

Two typical Dreamer crashes (rear-end into a slower car, visible several seconds before):

| Episode 1 | Episode 4 |
|---|---|
| ![Dreamer crash, episode 1](assets/dreamer_h5_crash_ep1.gif) | ![Dreamer crash, episode 4](assets/dreamer_h5_crash_ep4.gif) |

**Did Dreamer see the crash coming?** At every step we let Dreamer's world model imagine the next 5 seconds (16 imagined futures) and read off its predicted chance of a crash. AUROC measures how well this forecast separates the 5 seconds before a crash from all other moments (0.5 = no warning, 1.0 = perfect):

| Dreamer seed | 0 | 1 | 2 |
|---|---|---|---|
| AUROC of its own crash forecast | 0.81 | 0.73 | 0.84 |

So the world model sees many crashes coming, but the policy does not act on it in time: in the last 5 seconds before a crash, its most common action is already SLOWER.

### 3. Asking for help: own forecast vs. asking at random

Dreamer drives; when its own crash forecast is above a threshold, the backup driver drives that step ([`eval/run_handover.py`](eval/run_handover.py)). The control asks at random moments, equally often. Mean across 3 seeds:

| Ask when forecast > | Asks (% of steps) | Crashes, forecast | Crashes, random (same help) |
|---|---|---|---|
| never ask | 0% | 61% | 61% |
| 0.4 | 4.8% | 45.7% | 53.7% |
| 0.2 | 7.7% | 44.0% | 53.7% |
| 0.1 | 11.7% | 41.7% | 47.0% |
| 0.05 | 17.7% | 35.3% | 44.3% |

Road by road (same roads, same traffic), the forecast avoids **8.0 more crashes per 100 roads** than random asking (95% interval 2.6 to 13.5, over all seeds and thresholds). Letting the backup keep control for 3 seconds per request gave about the same gain (9.4, interval 3.8 to 15.2). The gain is largest for the seed whose forecast warns best (seed 2: 14 per 100 roads) and smallest for the weakest (seed 1: 3.5).

### 4. Which warning signal is best?

All 3 trained Dreamer models watch the same road while one of them drives ([`eval/run_signals.py`](eval/run_signals.py)). Three signals, judged by AUROC:

- **own:** the driving model's own crash forecast
- **average:** the average crash forecast of the 3 models
- **disagree:** how much the 3 models disagree about the next second's observation

| Traffic | Driver | Own | Average | Disagree |
|---|---|---|---|---|
| Normal | seed 0 | 0.81 | **0.84** | 0.58 |
| Normal | seed 1 | 0.73 | **0.78** | 0.61 |
| Normal | seed 2 | 0.84 | **0.85** | 0.60 |
| Aggressive (unseen) | seed 0 | 0.74 | **0.78** | 0.68 |
| Aggressive (unseen) | seed 1 | 0.66 | **0.73** | 0.63 |
| Aggressive (unseen) | seed 2 | 0.75 | **0.84** | 0.60 |

The average forecast is best in all 6 cases. On unseen traffic the single model's warning drops by 0.07–0.09, while the average drops by only 0.01–0.06.

### 5. Unseen traffic

Two test conditions, fixed before any agent was tested on them ([`envs/conditions.py`](envs/conditions.py), [`envs/traffic.py`](envs/traffic.py)):

- **dense:** 40 cars instead of 20, packed twice as close
- **aggressive:** other cars keep shorter gaps, accelerate and brake harder, and cut in more often

Crash rates, mean across 3 seeds:

| Agent | Normal | Dense | Aggressive |
|---|---|---|---|
| DQN | 40% | 98% | 30% |
| PPO | 25% | 98% | 7% |
| Dreamer (γ = 0.8) | 61% | 100% | 21% |
| Backup driver | 0% | 1% | 0% |

Neither condition is the "harder but fair" test we intended. In dense traffic the other cars move at about 16–17 m/s while our agents cannot go below 20 m/s, so they crash within seconds whatever they decide. Aggressive traffic moves faster, so our car is less often stuck behind slow cars, and it turned out easier. We report both as they are.

### Limits

- 3 training runs per agent; results vary between runs.
- The backup driver is a rule-based stand-in for a human.
- One simulator, with a low-dimensional observation (positions and speeds of 5 cars).
- AUROC measures warning quality; the handover comparison with the average forecast (rather than the own forecast) is not run yet.
- The ensemble has only 3 models, and the driving model is one of them.

## How to run

Run everything from the repository's top folder.

```
# baselines
python -m baselines.train_dqn --seed 0 --steps 50000
python -m baselines.train_ppo --seed 0

# Dreamer: see dreamer/README.md (trained in r2dreamer with model.horizon=5)

# evaluation on the 100 test roads (also --condition dense / aggressive)
python -m eval.run_eval --agent dqn --model models/dqn_seed0 --train-seed 0
python -m eval.run_eval --agent dreamer --model <r2dreamer run folder> --train-seed 0
python -m eval.run_eval --agent backup

# crash analysis (per-step records + Dreamer crash forecast)
python -m eval.analyze_crashes --agent dreamer --model <r2dreamer run folder> --train-seed 0

# asking for help: own forecast vs random asking
python -m eval.run_handover --model <r2dreamer run folder> --train-seed 0

# warning signals with several models: analysis, or full handover comparison
python -m eval.run_signals --mode analyze --models <run0>,<run1>,<run2> --driver 0
python -m eval.run_signals --mode handover --models <run0>,<run1>,<run2> --driver 0
```

## Repository structure

| Path | What it contains |
|------|------------------|
| `envs/conditions.py` | Creates every environment: normal (training), dense and aggressive (unseen tests) |
| `envs/traffic.py` | The aggressive driver model used for the other cars |
| `baselines/` | DQN and PPO training (Stable-Baselines3) |
| `dreamer/` | Patch adding the highway environment to r2dreamer, and how to train |
| `eval/run_eval.py` | Tests any agent on the fixed test roads; one CSV row per episode |
| `eval/summarize.py` | Summary tables per run and per algorithm |
| `eval/analyze_crashes.py` | Per-step crash analysis and Dreamer's crash forecast |
| `eval/backup_driver.py` | The rule-based backup driver |
| `eval/dreamer_agent.py` | Loads a trained Dreamer, drives, forecasts crashes, predicts the next observation |
| `eval/run_handover.py` | Dreamer asks for help on its own forecast vs. random asking |
| `eval/run_signals.py` | Own forecast vs. average forecast vs. disagreement, with 3 models |
| `results/` | All results (CSV); `eval_backup.csv` is the first backup driver, `eval_backup_v2.csv` the current one |
| `assets/` | GIFs used in this README |

Trained models (`models/`) and training logs (`logs/`) are not stored in the repository.

## Setup

1. Install PyTorch for your system first, using the command from [pytorch.org](https://pytorch.org/get-started/locally/) (pick a CUDA build if you have an NVIDIA GPU).
2. Install the other packages:

```
pip install -r requirements.txt
```

To reproduce the exact package versions used for the baseline results, use `requirements-lock.txt` instead (PyTorch is not listed there; install it as in step 1). Dreamer runs in Linux or WSL2, see [`dreamer/README.md`](dreamer/README.md).

## Roadmap

- [x] `highway-env` setup; DQN and PPO baselines with 3 seeds each
- [x] Shared evaluation on 100 fixed test roads
- [x] DreamerV3 world-model agent, 3 seeds, same discount as the baselines
- [x] Crash analysis: why agents crash, and whether Dreamer foresees it
- [x] Backup driver and asking for help on Dreamer's own forecast, compared against random asking
- [x] Warning signals with 3 models: own forecast, average forecast, disagreement
- [x] Unseen traffic: dense and aggressive
- [ ] Asking for help on the average forecast (handover comparison)
- [ ] Write-up as a short workshop paper

## Built on

- [highway-env](https://github.com/Farama-Foundation/HighwayEnv): the driving simulator
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3): the DQN and PPO implementations
- [r2dreamer](https://github.com/NM512/r2dreamer): the DreamerV3 implementation used
- Hafner et al., *Mastering Diverse Domains through World Models* (DreamerV3)

## License

MIT, see [LICENSE](LICENSE).