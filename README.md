# An Agent That Knows When to Ask

**Can an autonomous agent recognise when it is in danger, and hand control to a human at those moments?**

This project studies that question in a driving simulator, with a world-model agent (DreamerV3). It is a small, ongoing research project.

📄 **Preprint:** [An Agent That Knows When to Ask: Testing Warning Signals for Handing Control to a Backup Driver](https://www.preprints.org/manuscript/202612.2595/v1) (Preprints.org, 2026). DOI: [10.20944/preprints202612.2595.v1](https://doi.org/10.20944/preprints202612.2595.v1). See [Citation](#citation) below.

## Motivation

I build an LLM-based agent that designs Piping and Instrumentation Diagrams (P&IDs) for chemical plants. A key question for that agent is when to decide on its own and when to ask the engineer. Engineering design gives slow and expensive feedback, so the question is hard to study there directly.

A driving simulator gives fast, measurable feedback on every decision (did the car crash or not?). This project uses it to develop and test an "ask when in danger" method, which I then plan to bring back to the P&ID agent.

## Summary of findings

1. **Why the agents crash.** Almost all crashes are rear-ends: braking too late at high speed, or getting stuck behind a slower car (our car cannot drive slower than 20 m/s; only a lane change helps).
2. **Dreamer's world model sees many crashes coming.** Its own crash forecast is clearly higher in the seconds before a crash (AUROC 0.73–0.84), but its driving policy reacts too late.
3. **Asking for help works, and the best signals clearly beat asking at random.** When Dreamer hands control to a careful backup driver at the moments a signal flags, crashes fall from about 61% to as low as 5–9% on normal traffic. Road by road, time-to-collision and the average forecast avoid clearly more crashes than random asking with the same help on both traffic types; the single model's own forecast does so on unseen traffic, but not clearly on normal traffic.
4. **On familiar traffic, a one-line hand-written rule asks best.** Time-to-collision (gap to the car ahead ÷ closing speed) cuts crashes to 9% while asking at only about 5% of steps; the world-model signals need about 5 times more help to come close.
5. **On unseen traffic, averaging several world models works best.** The average crash forecast of 3 independently trained world models matches time-to-collision at low help and beats it at high help (2% crashes); a single model's own forecast falls behind.
6. **Ranking scores can mislead.** By AUROC, the world model's own forecast and time-to-collision warn equally well, yet in the actual handover the rule is far more efficient. Warning signals have to be tested in the closed loop.
7. **Disagreement between models is a weak warning** (AUROC 0.58–0.68): models trained the same way tend to agree even when they are wrong.
8. **Giving control back is risky too.** When the backup brakes below 20 m/s and hands back after one second, Dreamer finds itself at a speed it never saw in training and often makes an unsafe lane change. This is why asking more often with time-to-collision can lead to more crashes.

Limits: 3 training runs per agent, a rule-based backup driver standing in for a human, one simulator, and the two "unseen" traffic types turned out to be either nearly impossible (dense) or easier (aggressive) rather than a fair harder test. Details below.

## Setup of the study

- **Environment:** [`highway-env`](https://github.com/Farama-Foundation/HighwayEnv) `highway-fast-v0`: 3 lanes, 20 other cars, one decision per second, 30-second episodes. Actions: change lane left/right, keep, faster, slower. Our car's speed can be 20, 25 or 30 m/s.
- **Agents:** DQN and PPO (Stable-Baselines3) and DreamerV3 ([r2dreamer](https://github.com/NM512/r2dreamer) implementation, see [`dreamer/`](dreamer/)). All trained for 50,000 steps with 3 seeds and the same discount (γ = 0.8, i.e. Dreamer `model.horizon=5`).
- **Testing:** every agent drives the same 100 fixed test roads (test seeds 10000–10099, never used in training).
- **Backup driver** ([`eval/backup_driver.py`](eval/backup_driver.py)): a rule-based driver standing in for a human who takes over. It reads the true positions, changes lane when the next lane is clearly free, and otherwise brakes with the IDM car-following model (it may slow below 20 m/s, like a human). Its rules were set on separate practice roads, never on the test roads.
- **Warning signals** (when to ask): the driving model's **own** crash forecast; the **average** crash forecast of 3 world models; their **disagreement** about the next observation; and a hand-written baseline, **time-to-collision** with the car ahead (uses only information the agent also observes). Thresholds are set on separate practice roads.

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

### 3. First handover experiment: own forecast vs. asking at random

This first experiment used the first version of the backup driver (`eval_backup.csv`), which brakes less firmly; Result 5 repeats it with the current backup and more signals.

Dreamer drives; when its own crash forecast is above a threshold, the backup driver drives that step ([`eval/run_handover.py`](eval/run_handover.py)). The control asks at random moments, equally often. Mean across 3 seeds:

| Ask when forecast > | Asks (% of steps) | Crashes, forecast | Crashes, random (same help) |
|---|---|---|---|
| never ask | 0% | 61% | 61% |
| 0.4 | 4.8% | 45.7% | 53.7% |
| 0.2 | 7.7% | 44.0% | 53.7% |
| 0.1 | 11.7% | 41.7% | 47.0% |
| 0.05 | 17.7% | 35.3% | 44.3% |

Road by road (same roads, same traffic), the forecast avoids **8.0 more crashes per 100 roads** than random asking (95% interval 2.6 to 13.5, over all seeds and thresholds). Letting the backup keep control for 3 seconds per request gave about the same gain (9.4, interval 3.8 to 15.2). The gain is largest for the seed whose forecast warns best (seed 2: 14 per 100 roads) and smallest for the weakest (seed 1: 3.5).

### 4. How well each signal warns (no asking)

All 3 trained Dreamer models watch the same road while one of them drives ([`eval/run_signals.py`](eval/run_signals.py) `--mode analyze`). AUROC separates the 5 seconds before a crash from all other moments:

| Traffic | Driver | Own | Average | Disagree | Time-to-collision |
|---|---|---|---|---|---|
| Normal | seed 0 | 0.81 | **0.84** | 0.58 | 0.76 |
| Normal | seed 1 | 0.73 | 0.78 | 0.61 | **0.80** |
| Normal | seed 2 | 0.84 | **0.85** | 0.60 | 0.84 |
| Aggressive (unseen) | seed 0 | 0.74 | **0.78** | 0.68 | 0.64 |
| Aggressive (unseen) | seed 1 | 0.66 | 0.73 | 0.63 | **0.76** |
| Aggressive (unseen) | seed 2 | 0.75 | **0.84** | 0.60 | 0.70 |

Differences over all 3 drivers, with 95% intervals from resampling episodes ([`eval/compare_signals.py`](eval/compare_signals.py)):

| Difference in AUROC | Normal | Aggressive |
|---|---|---|
| Average − own | +0.031 (+0.008 to +0.052) | +0.066 (+0.019 to +0.117) |
| Own − time-to-collision | −0.009 (−0.039 to +0.021) | +0.017 (−0.044 to +0.078) |
| Average − time-to-collision | +0.022 (−0.006 to +0.049) | +0.082 (+0.037 to +0.131) |
| Own − disagreement | +0.192 (+0.148 to +0.233) | +0.081 (+0.022 to +0.138) |

By this score, averaging 3 models beats one model on both traffic types, the own forecast ties with time-to-collision, and disagreement is clearly the weakest.

### 5. Asking for help with each signal

Dreamer drives; when a signal is above its threshold, the current backup driver drives that step ([`eval/run_signals.py`](eval/run_signals.py) `--mode handover`). Thresholds aim at asking for 5%, 10% or 20% of steps (set on practice roads; the real share differs). Each run has a random-asking control with the same help. Mean across 3 drivers; "never ask": 61% (normal), 21% (aggressive).

| Traffic | Signal | Asks (% of steps) | Crashes | Random asking, same help |
|---|---|---|---|---|
| Normal | Time-to-collision | 4.2 / 5.3 / 10.5 | 16% / **9%** / 15% | 45% / 44% / 36% |
| Normal | Average forecast | 4.9 / 12.4 / 26.3 | 34% / 19% / **5%** | 45% / 34% / 15% |
| Normal | Own forecast | 5.3 / 13.3 / 29.7 | 35% / 26% / 15% | 43% / 29% / 12% |
| Aggressive | Time-to-collision | 2.7 / 5.6 / 9.4 | 10% / 10% / 16% | 22% / 20% / 20% |
| Aggressive | Average forecast | 6.7 / 13.8 / 27.7 | **8%** / 6% / **2%** | 20% / 21% / 15% |
| Aggressive | Own forecast | 4.7 / 11.5 / 29.2 | 17% / 11% / 7% | 22% / 19% / 13% |

- **Normal traffic:** time-to-collision reaches 9% crashes with help at about 5% of steps; the world-model signals need far more help for similar safety.
- **Aggressive traffic:** the average forecast matches time-to-collision at low help and is best with more help; the single model's own forecast is weakest.
- Although own forecast and time-to-collision have the same AUROC, the rule is much better at choosing *which few moments* to ask: it flags the seconds just before a rear-end, the most common crash.
- **Help that lasts:** after the backup drives, its speed setting can stay in effect while Dreamer continues. This added 1–5% of steps for the signals and 2–3 times more for random asking, so the gaps to random are, if anything, understated.

**Road by road** (same roads, same traffic): crashes avoided per 100 roads by the signal compared with random asking at the same help, pooled over 3 drivers and 3 thresholds, with 95% intervals from resampling roads:

| Traffic | Signal | Only random crashed | Only signal crashed | Advantage (95% interval) |
|---|---|---|---|---|
| Normal | Time-to-collision | 298 | 46 | **28.0** (22.2 to 34.0) |
| Normal | Average forecast | 187 | 80 | **11.9** (6.8 to 16.8) |
| Normal | Own forecast | 152 | 125 | 3.0 (−2.1 to 7.9) |
| Aggressive | Average forecast | 152 | 34 | **13.1** (9.4 to 17.1) |
| Aggressive | Time-to-collision | 141 | 61 | **8.9** (4.2 to 13.7) |
| Aggressive | Own forecast | 122 | 68 | **6.0** (2.3 to 9.7) |

With the current backup, the own forecast on normal traffic is not clearly better than random (its interval includes 0); in the first experiment, with the earlier backup, it was (Result 3).

**Handing control back.** For time-to-collision on normal traffic, asking more (aimed at 20% of steps) gave more crashes than asking less (aimed at 10%): 45 vs 27 crashes over 3 drivers. A check that logs every crash (`results/ttc_check.csv`) shows why:

| | Aimed at 10% | Aimed at 20% |
|---|---|---|
| Crashes (3 drivers) | 27 | 45 |
| Side / lane-change crashes | 19 | 42 |
| Dreamer driving at the crash second | 19 | 38 |
| Dreamer's speed just before those crashes | 17.4 m/s | 14.2 m/s |

The backup brakes, often below 20 m/s, and hands back after one second. Dreamer has never driven that slowly in training (its lowest speed is 20 m/s) and often changes lane into faster traffic. The most common pattern in the last three seconds is Dreamer → backup → Dreamer. So the extra crashes come from handing control back in an unfamiliar state, not from asking at the wrong moments.

### 6. Unseen traffic, no asking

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
- The ensemble has only 3 models, and the driving model is one of them.
- The share of steps with help can only be aimed at, not fixed, so signals are compared at somewhat different amounts of help.
- Driving is dominated by rear-end crashes, which is exactly the situation time-to-collision is built for.
- Intervals (bootstrap and Wilson) cover variation between roads, not between training runs.
- Help is handed back after one second, whatever the car's state; a backup that restores a normal speed before handing back was not tested.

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

# warning signals with several models: analysis, intervals, and handover comparison
python -m eval.run_signals --mode analyze --models <run0>,<run1>,<run2> --driver 0 --out results/analysis/signals_steps_v2.csv
python -m eval.compare_signals --file results/analysis/signals_steps_v2.csv
python -m eval.run_signals --mode handover --signals own,average,ttc --models <run0>,<run1>,<run2> --driver 0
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
| `eval/run_signals.py` | Warning signals (own, average, disagreement, time-to-collision) with 3 models: analysis and handover |
| `eval/compare_signals.py` | AUROC of each signal and differences with 95% bootstrap intervals |
| `results/` | All results (CSV); `eval_backup.csv` is the first backup driver, `eval_backup_v2.csv` the current one; `signals_handover.csv` and `analysis/signals_steps_v2.csv` hold Results 4–5; `overnight_log.txt` their printouts; `ttc_check.csv` the crash-by-crash check of handing control back |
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
- [x] Hand-written baseline (time-to-collision), confidence intervals, handover with own / average / time-to-collision
- [x] Preprint on Preprints.org ([DOI](https://doi.org/10.20944/preprints202612.2595.v1))
- [ ] Short workshop paper

## Built on

- [highway-env](https://github.com/Farama-Foundation/HighwayEnv): the driving simulator
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3): the DQN and PPO implementations
- [r2dreamer](https://github.com/NM512/r2dreamer): the DreamerV3 implementation used
- Hafner et al., *Mastering diverse control tasks through world models*, Nature, 2025 (DreamerV3)

## Citation

If you use this code or these results, please cite the preprint:

```bibtex
@article{srivastava2026agent,
  title   = {An Agent That Knows When to Ask: Testing Warning Signals for Handing Control to a Backup Driver},
  author  = {Srivastava, Sameer},
  journal = {Preprints},
  year    = {2026},
  doi     = {10.20944/preprints202612.2595.v1},
  url     = {https://www.preprints.org/manuscript/202612.2595/v1}
}
```

## License

MIT, see [LICENSE](LICENSE).