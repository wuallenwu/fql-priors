# Experiment log

Every Modal run is recorded here: what was launched, with which flags, and where the results are.
Append a row when launching; fill in status/notes when the run finishes.

## Where results live

Modal volume `fql-priors` (workspace `dguo3`), one directory per run:

```
/vol/exp/fql/<run_group>/sd<seed>_<YYYYMMDD_HHMMSS>/     # ::main runs
/vol/exp/fql/<group>/<env>/<prior>/sd<seed>_<time>/     # ::batch runs
    flags.json      all flags, incl. agent config (prior, alpha, ...)
    train.csv       training metrics every 5k steps (losses, prior_spread, onestep_spread)
    eval.csv        eval metrics every eval_interval (evaluation/success, episode.return)
    params_<step>.pkl   checkpoints every save_interval (~20 MB each)
```

Offline wandb files are written to the container's /tmp and are NOT kept. The CSVs are the record.

List / fetch:
```
modal volume ls fql-priors exp/fql/<path>
modal volume get fql-priors exp/fql/<path>/eval.csv ./local/eval.csv
```

## Runs

| Date (ET) | Group / path under `exp/fql/` | Env | Prior | Seeds | Steps | Flags beyond defaults | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-11-16 23:05 | `smoke/sd000_20261117_040542` | cube-single-play-singletask-v0 | mip | 0 | 20k | `--agent.alpha=300 --eval_interval=10000 --save_interval=10000` | done (4 min) | Smoke test of fql_prior. No NaNs; prior_spread=0; onestep_spread≈0.0035; success 0.66 at 20k. Checkpoints at 10k, 20k. |
| 2026-11-16 23:18 | `midway/cube-single-play-singletask-v0/flow/sd000_20261117_041758` | cube-single-play-singletask-v0 | flow | 0 | 1M | `--agent.alpha=300 --eval_interval=50000 --save_interval=100000` | done (~45 min) | Wave 1. Final success 0.98 (last-3 mean 0.98); FQL reproduces (paper: ~0.9+). prior_spread 0.06, onestep_spread 0.06. |
| 2026-11-16 23:18 | `midway/cube-single-play-singletask-v0/mip/sd000_20261117_041758` | cube-single-play-singletask-v0 | mip | 0 | 1M | same | done (~45 min) | Wave 1. Final 0.96 (last-3 0.96). prior_spread 0, onestep_spread 0.002. |
| 2026-11-16 23:18 | `midway/cube-single-play-singletask-v0/regression/sd000_20261117_041759` | cube-single-play-singletask-v0 | regression | 0 | 1M | same | done (~45 min) | Wave 1. Final 0.98 (last-3 0.93, noisier). prior_spread 0, onestep_spread 0.003. |
| 2026-11-17 00:02 | `midway/antmaze-large-navigate-singletask-v0/flow/sd000_20261117_050225` | antmaze-large-navigate-singletask-v0 | flow | 0 | 1M | `--agent.q_agg=min --agent.alpha=10 --eval_interval=50000 --save_interval=100000` | done (52 min) | Wave 2. Final 0.78 (last-3 0.80); noisy, 0.72-0.90 over last 300k. prior_spread 0.14, onestep_spread 0.14. |
| 2026-11-17 00:02 | `midway/antmaze-large-navigate-singletask-v0/mip/sd000_20261117_050227` | antmaze-large-navigate-singletask-v0 | mip | 0 | 1M | `--agent.q_agg=min --agent.alpha=10 --eval_interval=50000 --save_interval=100000` | done (74 min) | Wave 2. Final 0.96 (last-3 0.95). prior_spread 0, onestep_spread 0.007. Best on this env. |
| 2026-11-17 00:02 | `midway/antmaze-large-navigate-singletask-v0/regression/sd000_20261117_050225` | antmaze-large-navigate-singletask-v0 | regression | 0 | 1M | `--agent.q_agg=min --agent.alpha=10 --eval_interval=50000 --save_interval=100000` | done (45 min) | Wave 2. Final 0.92 (last-3 0.93). prior_spread 0, onestep_spread 0.007. |
| 2026-11-17 00:02 | `midway/scene-play-singletask-v0/flow/sd000_20261117_050227` | scene-play-singletask-v0 | flow | 0 | 1M | `--agent.alpha=300 --eval_interval=50000 --save_interval=100000` | done (99 min) | Wave 2. Final 0.96 (last-3 0.90); noisy (0.64-0.96 over last 400k). prior_spread 0.07, onestep_spread 0.06. |
| 2026-11-17 00:02 | `midway/scene-play-singletask-v0/mip/sd000_20261117_050227` | scene-play-singletask-v0 | mip | 0 | 1M | `--agent.alpha=300 --eval_interval=50000 --save_interval=100000` | done (86 min) | Wave 2. Final 0.62 (last-3 0.51). Peaked 0.84 at 250k then declined. prior_spread 0, onestep_spread 0.003. |
| 2026-11-17 00:02 | `midway/scene-play-singletask-v0/regression/sd000_20261117_050227` | scene-play-singletask-v0 | regression | 0 | 1M | `--agent.alpha=300 --eval_interval=50000 --save_interval=100000` | done (89 min) | Wave 2. Final 0.64 (last-3 0.56). Peaked 0.90 at 300k then declined. prior_spread 0, onestep_spread 0.004. |
| 2026-11-17 02:06 | `midway/cube-single-play-singletask-v0/flow/sd001_20261117_070654` | cube-single-play-singletask-v0 | flow | 1 | 1M | `--agent.alpha=300 --eval_interval=50000 --save_interval=100000` | done (54 min) | Wave 3. Final 0.92 (last-3 0.93), peak 1.00. prior_spread 0.06, onestep_spread 0.06. |
| 2026-11-17 02:06 | `midway/cube-single-play-singletask-v0/flow/sd002_20261117_070716` | cube-single-play-singletask-v0 | flow | 2 | 1M | `--agent.alpha=300 --eval_interval=50000 --save_interval=100000` | done (43 min) | Wave 3. Final 0.94 (last-3 0.92), peak 1.00. prior_spread 0.07, onestep_spread 0.06. |
| 2026-11-17 02:06 | `midway/cube-single-play-singletask-v0/mip/sd001_20261117_070720` | cube-single-play-singletask-v0 | mip | 1 | 1M | `--agent.alpha=300 --eval_interval=50000 --save_interval=100000` | done (39 min) | Wave 3. Final 0.90 (last-3 0.87), peak 0.98 at 50k. onestep_spread 0.002. |
| 2026-11-17 02:06 | `midway/cube-single-play-singletask-v0/mip/sd002_20261117_070721` | cube-single-play-singletask-v0 | mip | 2 | 1M | `--agent.alpha=300 --eval_interval=50000 --save_interval=100000` | done (60 min) | Wave 3. Final 0.88 (last-3 0.85), peak 0.98. onestep_spread 0.003. |
| 2026-11-17 02:06 | `midway/cube-single-play-singletask-v0/regression/sd001_20261117_070721` | cube-single-play-singletask-v0 | regression | 1 | 1M | `--agent.alpha=300 --eval_interval=50000 --save_interval=100000` | done (56 min) | Wave 3. Final 0.92 (last-3 0.93), peak 1.00. onestep_spread 0.003. |
| 2026-11-17 02:06 | `midway/cube-single-play-singletask-v0/regression/sd002_20261117_070722` | cube-single-play-singletask-v0 | regression | 2 | 1M | `--agent.alpha=300 --eval_interval=50000 --save_interval=100000` | done (65 min) | Wave 3. Final 0.94 (last-3 0.88), peak 1.00. onestep_spread 0.003. |
| 2026-11-17 02:06 | `midway/antmaze-large-navigate-singletask-v0/flow/sd001_20261117_070723` | antmaze-large-navigate-singletask-v0 | flow | 1 | 1M | `--agent.q_agg=min --agent.alpha=10 --eval_interval=50000 --save_interval=100000` | done (89 min) | Wave 3. Final 0.82 (last-3 0.75), peak 0.92. prior_spread 0.15, onestep_spread 0.14. |
| 2026-11-17 02:06 | `midway/antmaze-large-navigate-singletask-v0/flow/sd002_20261117_070721` | antmaze-large-navigate-singletask-v0 | flow | 2 | 1M | `--agent.q_agg=min --agent.alpha=10 --eval_interval=50000 --save_interval=100000` | done (57 min) | Wave 3. Final 0.80 (last-3 0.66), peak 0.84. prior_spread 0.15, onestep_spread 0.14. |
| 2026-11-17 02:06 | `midway/antmaze-large-navigate-singletask-v0/mip/sd001_20261117_070723` | antmaze-large-navigate-singletask-v0 | mip | 1 | 1M | `--agent.q_agg=min --agent.alpha=10 --eval_interval=50000 --save_interval=100000` | done (45 min) | Wave 3. Final 0.96 (last-3 0.97), peak 1.00. onestep_spread 0.007. |
| 2026-11-17 02:06 | `midway/antmaze-large-navigate-singletask-v0/mip/sd002_20261117_070724` | antmaze-large-navigate-singletask-v0 | mip | 2 | 1M | `--agent.q_agg=min --agent.alpha=10 --eval_interval=50000 --save_interval=100000` | done (50 min) | Wave 3. Final 0.78 (last-3 0.79), peak 0.98 at 550k then dropped. onestep_spread 0.007. |
| 2026-11-17 02:06 | `midway/antmaze-large-navigate-singletask-v0/regression/sd001_20261117_074729` | antmaze-large-navigate-singletask-v0 | regression | 1 | 1M | `--agent.q_agg=min --agent.alpha=10 --eval_interval=50000 --save_interval=100000` | done (51 min) | Wave 3. Final 0.94 (last-3 0.95), peak 0.98. onestep_spread 0.007. |
| 2026-11-17 02:06 | `midway/antmaze-large-navigate-singletask-v0/regression/sd002_20261117_075228` | antmaze-large-navigate-singletask-v0 | regression | 2 | 1M | `--agent.q_agg=min --agent.alpha=10 --eval_interval=50000 --save_interval=100000` | done (52 min) | Wave 3. Final 0.96 (last-3 0.93), peak 0.98. onestep_spread 0.007. |
| 2026-11-17 02:06 | `midway/scene-play-singletask-v0/flow/sd001_20261117_075740` | scene-play-singletask-v0 | flow | 1 | 1M | `--agent.alpha=300 --eval_interval=50000 --save_interval=100000` | done (65 min) | Wave 3. Final 0.78 (last-3 0.77), peak 0.98. prior_spread 0.06, onestep_spread 0.06. |
| 2026-11-17 02:06 | `midway/scene-play-singletask-v0/flow/sd002_20261117_080200` | scene-play-singletask-v0 | flow | 2 | 1M | `--agent.alpha=300 --eval_interval=50000 --save_interval=100000` | done (83 min) | Wave 3. Final 0.74 (last-3 0.63), peak 0.94 at 300k; noisy. prior_spread 0.06, onestep_spread 0.06. |
| 2026-11-17 02:06 | `midway/scene-play-singletask-v0/mip/sd001_20261117_080241` | scene-play-singletask-v0 | mip | 1 | 1M | `--agent.alpha=300 --eval_interval=50000 --save_interval=100000` | done (68 min) | Wave 3. Final 0.36 (last-3 0.32), peak 0.86 at 300k then declined. onestep_spread 0.003. |
| 2026-11-17 02:06 | `midway/scene-play-singletask-v0/mip/sd002_20261117_080732` | scene-play-singletask-v0 | mip | 2 | 1M | `--agent.alpha=300 --eval_interval=50000 --save_interval=100000` | done (67 min) | Wave 3. Final 0.40 (last-3 0.45), peak 0.82 at 550k then declined. onestep_spread 0.003. |
| 2026-11-17 02:06 | `midway/scene-play-singletask-v0/regression/sd001_20261117_080735` | scene-play-singletask-v0 | regression | 1 | 1M | `--agent.alpha=300 --eval_interval=50000 --save_interval=100000` | done (88 min) | Wave 3. Final 0.32 (last-3 0.33), peak 0.76 at 550k then declined. onestep_spread 0.004. |
| 2026-11-17 02:06 | `midway/scene-play-singletask-v0/regression/sd002_20261117_080739` | scene-play-singletask-v0 | regression | 2 | 1M | `--agent.alpha=300 --eval_interval=50000 --save_interval=100000` | done (81 min) | Wave 3. Final 0.34 (last-3 0.43), peak 0.84 at 100k then declined. onestep_spread 0.004. |
| 2026-11-17 14:41 | `alpha_sweep/a{30,100,1000}/scene-play-singletask-v0/regression`, `alpha_sweep/a{100,1000}/scene-play-singletask-v0/flow` (first attempt) | scene-play-singletask-v0 | regression, flow | 0 | 1M | (broken) | stopped after ~1 min | Launch-loop bug (zsh did not split `"regression 30"`): invalid prior and empty alpha. Apps ap-hutw…, ap-qRLa…, ap-aYXq…, ap-ygCc…, ap-yut4… stopped. Negligible cost. |
| 2026-11-17 14:43 | `alpha_sweep/a30/scene-play-singletask-v0/regression/sd000_20261117_194344` | scene-play-singletask-v0 | regression | 0 | 1M | `--agent.alpha=30` `--eval_interval=50000 --save_interval=100000` | done | Final last-3 0.27 (peak 0.40). |
| 2026-11-17 14:43 | `alpha_sweep/a100/scene-play-singletask-v0/regression/sd000_20261117_194640` | scene-play-singletask-v0 | regression | 0 | 1M | `--agent.alpha=100` `--eval_interval=50000 --save_interval=100000` | done | Final last-3 0.61 (peak 0.72). |
| 2026-11-17 14:43 | `alpha_sweep/a1000/scene-play-singletask-v0/regression/sd000_20261117_194832` | scene-play-singletask-v0 | regression | 0 | 1M | `--agent.alpha=1000` `--eval_interval=50000 --save_interval=100000` | done | Final last-3 0.29 (peak 0.46). |
| 2026-11-17 14:43 | `alpha_sweep/a100/scene-play-singletask-v0/flow/sd000_20261117_194427` | scene-play-singletask-v0 | flow | 0 | 1M | `--agent.alpha=100` `--eval_interval=50000 --save_interval=100000` | done | Final last-3 0.97 (peak 1.00). |
| 2026-11-17 14:43 | `alpha_sweep/a1000/scene-play-singletask-v0/flow/sd000_20261117_194503` | scene-play-singletask-v0 | flow | 0 | 1M | `--agent.alpha=1000` `--eval_interval=50000 --save_interval=100000` | done | Final last-3 0.48 (peak 0.70). |
| 2026-11-17 15:00 | analysis → `/vol/analysis/action_support_<env>.csv` | all 3 midway envs | all | 0,1,2 | (ckpts 100k..1M) | `analysis/action_support.py` defaults: 512 val states, 32 noises, k=10 | done | Action-support analysis on all 27 midway runs (spread, kNN distance to dataset actions, Q). Smoke-tested on `smoke/` ckpt first. Output CSVs for all 3 envs present on the volume (status filled in by dguo3). |
| 2026-11-17 08:20 | `alpha/antmaze-large-navigate-singletask-v0/flow/alpha3/sd000_20261117_213954` | antmaze-large-navigate-singletask-v0 | flow | 0 | 1M | `--agent.q_agg=min --agent.alpha=3 --eval_interval=50000 --save_interval=100000` | done (96 min) | Alpha sweep stage 1 (published alpha=10). Final 0.76 (last-3 0.60), peak 0.94 at 550k then declined. |
| 2026-11-17 08:20 | `alpha/antmaze-large-navigate-singletask-v0/flow/alpha30/sd000_20261117_213957` | antmaze-large-navigate-singletask-v0 | flow | 0 | 1M | `--agent.q_agg=min --agent.alpha=30 --eval_interval=50000 --save_interval=100000` | done (90 min) | Alpha sweep stage 1 (published alpha=10). Final 0.60 (last-3 0.52), peak 0.64. |
| 2026-11-17 08:20 | `alpha/antmaze-large-navigate-singletask-v0/flow/alpha100/sd000_20261117_214007` | antmaze-large-navigate-singletask-v0 | flow | 0 | 1M | `--agent.q_agg=min --agent.alpha=100 --eval_interval=50000 --save_interval=100000` | done (92 min) | Alpha sweep stage 1 (published alpha=10). Final 0.02 (last-3 0.04): near-BC flow fails on antmaze-large. |
| 2026-11-17 08:20 | `alpha/scene-play-singletask-v0/mip/alpha100/sd000_20261117_214440` | scene-play-singletask-v0 | mip | 0 | 1M | `--agent.alpha=100 --eval_interval=50000 --save_interval=100000` | done (69 min) | Alpha sweep stage 1 (published alpha=300). Final 0.66 (last-3 0.57), peak 0.86 at 650k. Relaunched 16:49 after stopping app `ap-ZpwoAWuFLv1HtHMAzm3Xoj` (its queued regression alpha100/1000 duplicated the `alpha_sweep` rows above); partial dirs from the stopped app deleted. |
| 2026-11-17 08:20 | `alpha/scene-play-singletask-v0/mip/alpha1000/sd000_20261117_214441` | scene-play-singletask-v0 | mip | 0 | 1M | `--agent.alpha=1000 --eval_interval=50000 --save_interval=100000` | done (79 min) | Alpha sweep stage 1 (published alpha=300). Final 0.00 (last-3 0.14), peak 0.70 at 250k then collapsed. Relaunched 16:49 after stopping app `ap-ZpwoAWuFLv1HtHMAzm3Xoj` (its queued regression alpha100/1000 duplicated the `alpha_sweep` rows above); partial dirs from the stopped app deleted. |
| 2026-11-17 08:20 | `alpha/scene-play-singletask-v0/mip/alpha3000/sd000_20261117_221731` | scene-play-singletask-v0 | mip | 0 | 1M | `--agent.alpha=3000 --eval_interval=50000 --save_interval=100000` | done (97 min) | Alpha sweep stage 1 (published alpha=300). Final 0.02 (last-3 0.05), peak 0.62 at 250k then collapsed. First attempt `sd000_20261117_214441` died at ~400k (container lost, 29 min); Modal re-ran it as this dir; partial dir deleted from the volume. Relaunched 16:49 after stopping app `ap-ZpwoAWuFLv1HtHMAzm3Xoj` (its queued regression alpha100/1000 duplicated the `alpha_sweep` rows above); partial dirs from the stopped app deleted. |
| 2026-11-17 08:20 | (not run) | scene-play-singletask-v0 | regression | 0 | 1M | `--agent.alpha=100 --eval_interval=50000 --save_interval=100000` | cancelled before start | Not run: duplicates the teammate's `alpha_sweep` regression run at this alpha (same seed, same flags); use that row instead. |
| 2026-11-17 08:20 | (not run) | scene-play-singletask-v0 | regression | 0 | 1M | `--agent.alpha=1000 --eval_interval=50000 --save_interval=100000` | cancelled before start | Not run: duplicates the teammate's `alpha_sweep` regression run at this alpha (same seed, same flags); use that row instead. |
| 2026-11-17 08:20 | `alpha/scene-play-singletask-v0/regression/alpha3000/sd000_20261117_214356` | scene-play-singletask-v0 | regression | 0 | 1M | `--agent.alpha=3000 --eval_interval=50000 --save_interval=100000` | done (76 min) | Alpha sweep stage 1 (published alpha=300). Final 0.10 (last-3 0.17), peak 0.28. Relaunched 16:49 (see mip rows). |
| 2026-11-29 02:05 | analysis → `/vol/analysis/smoke_rollout.csv` | cube-single-play-singletask-v0 | mip | 0 | (smoke ckpts 10k, 20k) | `analysis/action_support.py --rollout_episodes 2 --n_states 64` | done (~3 min, app `ap-176nAT0BiM4a2cMQclRyye`) | Smoke test of the new rollout-state mode (states visited by the one-step policy in eval episodes instead of val states). Both rows written; new columns `state_dist`, `rollout_success`, `rollout_states` present. |
| 2026-11-29 02:10 | analysis → `/vol/analysis/rollout_scene-play-singletask-v0_flow.csv` | scene-play-singletask-v0 | flow | 0,1,2 | (ckpts 100k..1M) | `analysis/action_support.py --rollout_episodes 10` (512 states, 32 noises, k=10) | done (~12 min, app `ap-l6TzMBrh03MQVeg9tqpgvh`) | Rollout-state action support (TA-endorsed post-midway analysis). One job per prior to stay under the 2 h analysis timeout. 30 rows; CSV + figure in `results/action_support/`. Outcome (all three priors): visited states sit 2.0-2.4 standardized units from the nearest training states vs 1.99 for held-out dataset states, with no prior consistently farther; one-step action distance to nearby dataset actions (0.28-0.38) and Q(one-step) - Q(nearest dataset action) (0.1-1.7) overlap across priors at every checkpoint, and neither grows as MIP/regression decline. The scene decline is not visible at visited states either. |
| 2026-11-29 02:12 | analysis → `/vol/analysis/rollout_scene-play-singletask-v0_mip.csv` | scene-play-singletask-v0 | mip | 0,1,2 | (ckpts 100k..1M) | same | done (~16 min, app `ap-8QrHpEhVx3r4kKpEPtomAT`) | See flow row. |
| 2026-11-29 02:13 | analysis → `/vol/analysis/rollout_scene-play-singletask-v0_regression.csv` | scene-play-singletask-v0 | regression | 0,1,2 | (ckpts 100k..1M) | same | done (~11 min, app `ap-SJht3rh9kLPT40gbkF36HF`) | See flow row. |
| 2026-11-29 02:30 | analysis → `/vol/analysis/smoke_eval_sampling.csv` | cube-single-play-singletask-v0 | mip | 0 | (smoke ckpt 20k) | `analysis/eval_sampling.py --num_episodes 2` | done (~3 min, app `ap-ptSy0CP1gHGdocZBgzTsbF`) | Smoke test of the sampling-mode evaluation (stochastic / zero / mean z). 3 rows written. |
| 2026-11-29 02:35 | analysis → `/vol/analysis/eval_sampling_scene-play-singletask-v0_flow_sd0.csv` | scene-play-singletask-v0 | flow | 0 | (ckpts 200k,400k,...,1M) | `analysis/eval_sampling.py` defaults: 50 episodes x {stochastic, zero, mean(32 z)} | done (~28 min, app `ap-9wrx5pwZCekZUAvRSegmu0`) | Much Ado Evidence B inside FQL: does the flow arm's success depend on sampling z at deployment? One job per seed. Outcome (3 seeds, mean over the 5 checkpoints): stochastic z 0.77, z=0 0.41, mean over 32 z 0.48. The drop holds at every checkpoint and every seed; at 1M the deterministic modes (0.34 / 0.53) land in the MIP / regression range (0.43 / 0.44). Opposite of Much Ado's BC finding: the flow arm's deployed one-step policy needs its sampling. CSVs + figure in `results/eval_sampling/`. |
| 2026-11-29 02:36 | analysis → `/vol/analysis/eval_sampling_scene-play-singletask-v0_flow_sd1.csv` | scene-play-singletask-v0 | flow | 1 | same | same | done (~30 min, app `ap-41nY5zLVS9BvpxdhJe41N0`) | See seed-0 row. |
| 2026-11-29 02:37 | analysis → `/vol/analysis/eval_sampling_scene-play-singletask-v0_flow_sd2.csv` | scene-play-singletask-v0 | flow | 2 | same | same | done (~31 min, app `ap-6LVo2SE09sgshSYk2unqqr`) | See seed-0 row. |
| 2026-11-29 02:41 | `smoke/sd000_20261129_074134` | pointmaze-medium-navigate-singletask-v0 | flow | 0 | 20k | `--agent.alpha=10 --agent.q_agg=min --eval_interval=10000 --save_interval=10000` (alpha/q_agg borrowed from antmaze; FQL published no pointmaze settings) | done (~4 min, app `ap-eMr7HbRpNxJ5OhGPGO6cpf`) | Smoke test for the multimodal-regime env. No NaNs; prior_spread 0.56, onestep_spread 0.55 (matches the dataset's local action std 0.55); success 0.02 at 20k (too early to judge). ~2.1 ms/train step; eval of 50 x 1000-step episodes dominates, est. ~1 h per 1M-step run. Logs in `results/smoke/pointmaze_sd000_20261129_074134/`. |
| 2026-11-29 02:53 | `pointmaze/pointmaze-medium-navigate-singletask-v0/flow/sd000_20261129_075309` | pointmaze-medium-navigate-singletask-v0 | flow | 0 | 1M | `--agent.q_agg=min --agent.alpha=10 --eval_interval=50000 --save_interval=100000` (alpha/q_agg borrowed from antmaze; not published for this env) | running (app `ap-fl85Eisk38NQetFNRpSBUE`) | Multimodal-regime env (state-level multimodality confirmed in `results/multimodality/`). Seed 0 first; seeds 1-2 only if curves look sane. |
| 2026-11-29 02:53 | `pointmaze/pointmaze-medium-navigate-singletask-v0/mip/sd000_20261129_075309` | pointmaze-medium-navigate-singletask-v0 | mip | 0 | 1M | same | running (app `ap-fl85Eisk38NQetFNRpSBUE`) | |
| 2026-11-29 02:53 | `pointmaze/pointmaze-medium-navigate-singletask-v0/regression/sd000_20261129_075309` | pointmaze-medium-navigate-singletask-v0 | regression | 0 | 1M | same | running (app `ap-fl85Eisk38NQetFNRpSBUE`) | |
| 2026-11-29 03:02 | analysis → `/vol/analysis/smoke_eval_sampling_noise.csv` | cube-single-play-singletask-v0 | mip | 0 | (smoke ckpt 20k) | `analysis/eval_sampling.py --modes noise0.1 --num_episodes 2` | done (~3 min, app `ap-FCF29tIK0VDtFWUn3oTl7X`) | Smoke test of the new `noise<s>` mode (Gaussian action noise added at deployment). 1 row written. |

## Planned (not launched; needs approval)

| Wave | Group | Envs | Priors | Seeds | Steps | Flags |
|---|---|---|---|---|---|---|
| 1 (launched, see above) | `midway` | cube-single-play-singletask-v0 | flow, mip, regression | 0 | 1M | published alpha (300); `--eval_interval=50000 --save_interval=100000` |
| 2 (launched, see above) | `midway` | antmaze-large-navigate-singletask-v0 (alpha=10, q_agg=min), scene-play-singletask-v0 (alpha=300) | flow, mip, regression | 0 | 1M | same |
| 3 (launched, see above) | `midway` | all three envs | flow, mip, regression | 1, 2 | 1M | same |
| alpha stage 1 (launched, see above) | `alpha` | antmaze-large (flow: alpha 3, 30, 100), scene-play (mip, regression: alpha 100, 1000, 3000) | losing arm per env | 0 | 1M | published flags with alpha replaced |
| alpha stage 2 (not needed: stage 1 showed no losing arm reaches the winner at any alpha; see `results/alpha/summary.png`) | - | - | - | - | - | - |

Launch command (per wave):
```
modal run --detach modal_app.py::batch --envs <env1,env2> --priors flow,mip,regression --seeds <0 | 1,2> --run-group midway
```

## Compute usage (A10G GPU-hours, estimated from run durations; exact figure: Modal dashboard > Usage)

| Launch | Runs | Approx. GPU-h | Notes |
|---|---|---|---|
| Image build + dataset downloads | - | < 0.5 | one-time per workspace / env |
| Smoke test | 1 | 0.1 | 20k steps, 4 min |
| Wave 1 | 3 | 2.3 | ~45 min per 1M-step run on cube-single |
| Wave 2 | 6 | 7.4 | antmaze 45-74 min, scene-play 86-99 min per 1M-step run (wall time from train.csv) |
| Wave 3 | 18 | 18.6 | wall time from train.csv: cube 39-65 min, antmaze 45-89 min, scene 65-88 min; all 18 finished in ~2 h 5 min wall-clock (app `ap-gWYSASyRHUbY8HuSL7HD4A`) |
| Alpha sweep stage 1 (dguo3) | 7 (+1 partial retry) | 10.5 | antmaze 90-96 min, scene 69-97 min (slower than midway: 7-10 runs sharing the workspace at once); +0.5 for the lost mip alpha3000 attempt |
| Alpha sweep (allenwu, `alpha_sweep`) | 5 | 7.3 | scene 67-121 min |
| Action-support analysis (allenwu) | 3 jobs | ~1 (est.) | see Modal dashboard |
| Rollout-state action support, scene (dguo3) | 3 jobs + smoke | ~0.7 | 11-16 min each (10 eval episodes per checkpoint x 30 checkpoints) |
| Sampling-mode eval, scene flow (dguo3) | 3 jobs + 2 smoke | ~1.6 | 28-31 min each (50 episodes x 3 modes x 5 checkpoints) |
| Pointmaze smoke + seed 0 (dguo3) | 1 smoke + 3 runs | ~3 (est.) | fill in when the runs finish |
| **Total so far** | 43 runs + analysis | **~54** | all stage-1 sweep runs done; no stage 2 needed (no losing arm reaches the winner at any alpha) |
