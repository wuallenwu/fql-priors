# fql-priors: milestones and results (as of Sun Nov 30, 2026, 14:15)

Team: Allen Wu, Daniel Guo. 10-703 final project. Question: how does the choice of behavior prior
(flow, MIP, regression) inside Flow Q-Learning affect offline RL, and what property of the prior
explains the differences? Original hypothesis: distribution learning matters more in RL than in BC,
so flow >= MIP >= regression on multimodal data and a near-tie on unimodal data.

Status: all approved experiments are done, nothing is running on Modal, 109 training runs plus the
analysis jobs, about 137 A10G GPU-hours (roughly $150 of the $500 team credit). Remaining work is
the video (Dec 1), poster (Dec 2/4) and final report (Dec 8). Full per-run record: `EXPERIMENTS.md`.

## 1. Timeline

| When | Milestone |
|---|---|
| Nov 15-16 | Repo and infrastructure. Official FQL imported untouched; `agents/fql_prior.py` adds `--agent.prior={flow,mip,regression}` on the same `ActorVectorField` network, logs `prior_spread` / `onestep_spread`. Verified locally: `prior=flow` is bit-identical to FQL; MIP / regression spread is 0. Modal app with a parallel batch launcher, run log (`EXPERIMENTS.md`), fetch + plot scripts. |
| Nov 16-17 | Midway grid: 3 envs x 3 priors x 3 seeds = 27 runs at 1M steps, FQL's published alpha for every prior. FQL reproduces (flow on cube 0.94 vs paper 0.97, antmaze 0.74 vs 0.80, scene 0.77 vs 0.76, all inside the paper's error bars). |
| Nov 17 | Per-prior alpha sweep (12 runs, seed 0): no losing arm reaches the winner at any alpha, so the midway ranking is not an alpha artifact. Action-support analysis (TA point 4) on all 27 runs. |
| Nov 18 | Midway report submitted. Feedback (Nov 29): 20/20; regression-in-FQL confirmed as the intended baseline; the scene "peak then decline" flagged as interesting; rollout-state analysis endorsed. |
| Nov 29 (a.m.) | Mechanism work. Dataset multimodality measured (the midway datasets are not multimodal at the state level). Much Ado's "Evidence B" inside FQL: flow's one-step policy needs its sampling at deployment. Deployment-time action noise recovers the deterministic priors on scene. Antmaze mirror test, z=0 distillation arm, perturbed-state test. Two-channel explanation reached. |
| Nov 29 (midday) | A genuinely multimodal dataset found (pointmaze-medium-navigate). Flow at the borrowed alpha 10 is the worst arm; at alpha 3 it is perfect at every eval. Fair alpha-3 comparison with 3 seeds: endpoint tie, reliability gap. Stochastic MIP method arm on 4 envs. |
| Nov 29 (p.m.) | Stall analysis explains the scene decline and when stochasticity is needed. Pointmaze-large (same multimodality, harder): below the ceiling, 3 seeds, the hypothesized ordering holds. t*=0.75 negative with a measured reason. |
| Nov 29 (evening) | Closing the gaps. Stall analysis on pointmaze-large: the maze collapses are stalls at walls, and 0.5 action noise on the deterministic checkpoints does at least as well as flow. Spread-matched MIP (deterministic MIP plus Gaussian noise of flow's size inside training): ties flow on the large maze, recovers 40% of the gap on scene. Stochastic MIP seeds 1-2 on the large maze. |

## 2. Results

Success = OGBench eval success rate. "Last-3" = mean of the last three evals (900k-1M). "Mean over
evals" = mean of the 19 evals from 100k to 1M (used where the deterministic arms collapse to 0
intermittently). Mean +- std over seeds unless noted.

### 2.1 Midway grid (published alpha, 3 seeds, last-3 success)

| env | alpha | flow | MIP | regression | one-step spread flow / MIP / reg |
|---|---|---|---|---|---|
| cube-single-play | 300 | 0.94 +- 0.03 | 0.89 +- 0.05 | 0.91 +- 0.02 | 0.06 / 0.002 / 0.003 |
| antmaze-large-navigate | 10 | 0.74 +- 0.06 | 0.90 +- 0.08 | 0.93 +- 0.01 | 0.14 / 0.007 / 0.007 |
| scene-play | 300 | 0.77 +- 0.11 | 0.43 +- 0.08 | 0.44 +- 0.10 | 0.06 / 0.003 / 0.004 |

- The prior moves success by up to 34 points, and the best prior changes with the environment.
- MIP and regression behave the same everywhere, and both collapse the deployed one-step policy to one
  action per state (spread < 0.01, as their samplers are deterministic).
- On scene the deterministic priors peak at 0.8-0.9 around 300k and then decline to ~0.4.
- Alpha sweep (seed 0): antmaze flow at alpha 3 / 30 / 100 = 0.60 / 0.52 / 0.04 (vs 0.74 at 10); scene MIP
  at 100 / 1000 / 3000 = 0.57 / 0.14 / 0.05 (vs 0.43 at 300); scene regression at 30 / 100 / 1000 / 3000 =
  0.27 / 0.61 / 0.29 / 0.17. Ranking unchanged.
- Diagnostics at dataset states (critic Q, TD loss, held-out MSE) and at visited states (distance to the
  data, Q of the one-step action) are near-identical across priors while success diverges, so the scene
  decline is not off-support drift, critic exploitation, or alpha.

### 2.2 Are the datasets multimodal? (`results/multimodality/`)

k-NN in standardized observation space (k=10; k=5 and k=20 agree). Centroid gap > 1 means the mean of
the neighbors' actions lies between clusters; a single-Gaussian null gives ~0.61.

| dataset | centroid gap | states with gap > 2 | local / global action std |
|---|---|---|---|
| antmaze-large-navigate | 0.66 | 0% | 0.39 |
| cube-single-play | 0.73 | ~1% | 0.33 |
| scene-play | 0.81 | 2% | 0.37 |
| pointmaze-medium-navigate | 0.98 | 7.4% | 0.79 |
| pointmaze-large-navigate | 1.03 | 7.9% | 0.80 |
| pointmaze-giant-navigate | 1.02 | 9.6% | 0.79 |

The three midway datasets are unimodal at the single-step level (high-dimensional observations resolve the
ambiguity, as Much Ado argues for BC). The pointmaze datasets, whose observation is a 2-D position with a
hidden goal, are the only genuinely multimodal ones we have. So the midway grid never tested the hypothesis
where it bites, and pointmaze is where it is tested.

### 2.3 Mechanism: deployment-time stochasticity (`results/eval_sampling/`)

Same checkpoints (200k..1M, 3 seeds), different deployment: flow's one-step policy with z sampled / z=0 /
mean over 32 z; MIP and regression as trained / with Gaussian action noise.

| env | flow: sampled / z=0 / mean-z | MIP: as trained / +noise | regression: as trained / +noise |
|---|---|---|---|
| scene-play | 0.77 / 0.41 / 0.48 | 0.42 / 0.59 (0.05) / 0.71 (0.1) | 0.54 / 0.69 / 0.77 |
| antmaze-large | 0.74 / 0.61 / 0.62 (equal at 1M) | 0.92 / 0.91 / 0.91 | 0.87 / 0.87 / 0.87 |
| cube-single | 0.97 / 0.94 / 0.97 | 0.94 / 0.93 / 0.93 | 0.88 / 0.89 / 0.90 |
| pointmaze-medium (alpha 10, seed 0) | 0.41 / 0.09 / 0.06 | 0.60 / 0.90 (0.25) / 0.94 (0.5) | 0.78 / 0.85 / 0.93 |

- Scene: removing flow's sampling drops it into the MIP / regression range; adding noise of flow's size
  to MIP / regression lifts them to flow's level. The opposite of Much Ado's BC finding: inside FQL the
  flow-distilled policy needs its stochasticity.
- Antmaze and cube: stochasticity is irrelevant in both directions.
- Pointmaze: noise matched to the dataset's action spread turns the bistable deterministic priors into
  near-perfect policies.

### 2.4 Mechanism: the distillation target (`results/flowdet/`)

Same flow prior, but the one-step policy is distilled toward and deployed at z=0 (one target per state):

| env | flow (z=0 target) | flow | MIP | regression |
|---|---|---|---|---|
| antmaze-large | 0.94 +- 0.01 | 0.74 | 0.90 | 0.93 |
| scene-play | 0.46 +- 0.17 | 0.77 | 0.43 | 0.44 |

Flow's antmaze deficit is entirely the spread of its distillation target at alpha 10; with one target per
state the flow prior matches the deterministic priors. On scene the same change produces deterministic-prior
behavior, as the z=0 eval predicted.

Two channels, then: (i) the stochasticity the prior hands the deployed one-step policy (explains scene and
pointmaze), (ii) the spread of the regularization target during training (explains antmaze). Neither is
"modeling the data distribution".

### 2.5 Pointmaze: the multimodal regime (`results/pointmaze/`, `results/smip/`, `results/nmip_std0.48/`)

FQL publishes no pointmaze settings. At the borrowed antmaze alpha 10, flow was the worst arm (last-3 0.31,
one-step spread 0.51 = the dataset's spread, close to a random walk) while MIP / regression reached 0.8-1.0
but alternated with exact-0.00 evals. The flow alpha check gave 1.00 at every eval from 100k at alpha 3, so
alpha 3 is used for all arms.

pointmaze-medium, alpha 3, 3 seeds, 19 evals per seed from 100k:

| arm | last-3 | mean over evals | evals at exactly 0 | evals at 1.00 | deployed spread |
|---|---|---|---|---|---|
| flow | 1.00 +- 0.00 | 1.00 | 0 / 57 | 56 / 57 | 0.48 |
| spread-matched MIP (noise 0.48) | 1.00 +- 0.01 | 1.00 | 0 / 57 | 52 / 57 | 0.39 |
| stochastic MIP | 0.93 +- 0.10 | 0.96 | 0 / 57 | 44 / 57 | 0.11 |
| MIP | 0.82 +- 0.14 | 0.89 | 2 / 57 | 33 / 57 | 0.005 |
| regression | 0.83 +- 0.13 | 0.86 | 4 / 57 | 33 / 57 | 0.005 |

pointmaze-large, alpha 3, 3 seeds per arm:

| arm | last-3 | mean over evals | best eval | evals at exactly 0 | deployed spread |
|---|---|---|---|---|---|
| flow | 0.15 +- 0.04 | 0.13 +- 0.05 | 0.39 +- 0.11 | 10 / 57 | 0.50 |
| spread-matched MIP (noise 0.5) | 0.12 +- 0.02 | 0.14 +- 0.01 | 0.42 +- 0.09 | 4 / 57 | 0.41 |
| stochastic MIP (t*=0.9) | 0.05 +- 0.04 | 0.09 +- 0.02 | 0.49 +- 0.13 | 32 / 57 | 0.10 |
| MIP | 0.06 +- 0.09 | 0.04 +- 0.01 | 0.55 +- 0.05 | 53 / 57 | 0.004 |
| regression | 0.00 +- 0.00 | 0.01 +- 0.01 | 0.20 +- 0.28 | 56 / 57 | 0.004 |

- On medium every arm can reach 1.00; the difference is reliability. A deterministic one-step policy
  commits to one heading per state, and intermittently that heading is wrong everywhere. Given flow's
  spread as isotropic noise, MIP is as reliable as flow (lowest eval 0.92 vs 0.98; MIP alone 0.00).
- On large, below the ceiling, the ordering flow ~ spread-matched MIP > stochastic MIP > MIP > regression holds
  across seeds.
  The deterministic priors' rare successes are isolated spikes of 0.5-0.6 followed by 0.
- In both mazes the collapse rate is monotone in the deployed policy's spread (0.004 -> 0.10 -> 0.41 -> 0.50).

### 2.6 Stochastic MIP: a method arm (`results/smip/`, `results/smip_t075/`)

MIP's second step fed t* a0 + (1 - t*) z instead of t* a0 (Much Ado's two-step variant), so the prior
and the distilled policy become stochastic at MIP's two-evaluation cost.

| env | stochastic MIP | MIP | flow | deployed spread sMIP / flow |
|---|---|---|---|---|
| scene-play | 0.58 +- 0.14 | 0.43 | 0.77 | 0.038 / 0.060 |
| antmaze-large | 0.90 +- 0.04 | 0.90 | 0.74 | 0.072 / 0.138 |
| cube-single | 0.98 +- 0.02 | 0.89 | 0.94 | 0.039 / 0.060 |
| pointmaze-medium (mean over evals) | 0.96 | 0.89 | 1.00 | 0.11 / 0.48 |
| pointmaze-large (mean over evals) | 0.09 +- 0.02 | 0.04 | 0.13 | 0.10 / 0.50 |

Positive but partial: the second step contracts the noise it is fed, so it injects about two-thirds of
flow's spread on scene and recovers a bit under half of flow's gain. t* = 0.75 (2.5x the input noise)
made it worse (scene 0.36 +- 0.05, spread 0.015): a second step trained to remove more noise denoises
harder. Success tracks the deployed spread (0.015 / 0.038 / 0.060 -> 0.36 / 0.58 / 0.77), but t* is the
wrong knob; deployment-time noise is the direct one.

### 2.6b Spread-matched MIP (`results/nmip/`, `results/nmip_std0.1/`, `results/nmip_std0.15/`, `results/nmip_std0.14/`,
`results/nmip_std0.18/`, `results/nmip_std0.48/`)

The direct test of "is it only the spread?": deterministic MIP with Gaussian noise of flow's measured one-step
spread added to the sampler's output, so the distilled policy has flow's spread and the critic trains against it.
On scene two more arms use 0.1 and 0.15, about 1.4x and 2x flow's spread. On antmaze, where flow's wider target costs it, the
same construction asks the converse: does flow-sized isotropic spread cost a deterministic prior?

| env | spread-matched MIP | flow | stochastic MIP (t*=0.9) | MIP | deployed spread, matched / flow |
|---|---|---|---|---|---|
| pointmaze-medium (mean over evals) | 1.00 +- 0.00, 0 / 57 zero evals | 1.00 +- 0.00, 0 / 57 | 0.96 +- 0.00, 0 / 57 | 0.89 +- 0.01, 2 / 57 | 0.39 / 0.48 |
| pointmaze-large (mean over evals) | 0.14 +- 0.01, 4 / 57 zero evals | 0.13 +- 0.05, 10 / 57 | 0.09 +- 0.02, 32 / 57 | 0.04, 53 / 57 | 0.41 / 0.50 |
| scene-play, noise 0.06 (last-3) | 0.56 +- 0.07 | 0.77 +- 0.11 | 0.58 +- 0.14 | 0.43 +- 0.08 | 0.051 / 0.060 |
| scene-play, noise 0.1 (last-3) | 0.68 +- 0.08 | 0.77 +- 0.11 | 0.58 +- 0.14 | 0.43 +- 0.08 | 0.085 / 0.060 |
| scene-play, noise 0.15 (last-3) | 0.63 +- 0.06 | 0.77 +- 0.11 | 0.58 +- 0.14 | 0.43 +- 0.08 | 0.128 / 0.060 |
| antmaze-large, noise 0.14 (last-3) | 0.86 +- 0.03 | 0.74 +- 0.06 | 0.90 +- 0.04 | 0.90 +- 0.08 | 0.109 / 0.138 |
| antmaze-large, noise 0.18 (last-3) | 0.76 +- 0.15 | 0.74 +- 0.06 | 0.90 +- 0.04 | 0.90 +- 0.08 | 0.138 / 0.138 |

On both mazes it ties flow, at the ceiling on medium (1.00, no eval below 0.92) and with fewer collapses on large:
flow's advantage there is its spread and nothing else. On scene,
noise matched to flow's average spread recovers 40% of the gap, the same as stochastic MIP (spread 0.038), and
noise of 0.1 (1.4x flow's) recovers about three quarters, landing just under flow: the last-3 overlap within seed
spread, the means over evals (0.66 +- 0.03 vs 0.75 +- 0.03) do not. Noise of 0.15 adds nothing (0.63 / 0.65, equal
to the 0.1 arm within seeds), so the dose-response rises and then plateaus: 0.43 at spread 0, 0.56 at 0.051,
0.68 at 0.085, 0.63 at 0.128, while flow gets 0.77 from 0.060. Isotropic noise inside training saturates about
0.1 under flow on scene: the amount of spread accounts for roughly 70% of the gap, and the rest needs the shape of
flow's spread (state-dependent, data-shaped), not more of it.

On antmaze the converse, and the dose-response is convex. Isotropic noise at 80% of flow's spread costs MIP
about 0.04 (0.90 -> 0.86 last-3, 0.88 -> 0.83 mean over evals), but at flow's exact spread (0.138, the noise-0.18
arm) it costs 0.14 on last-3 (0.76 +- 0.15; one seed collapses on its last two evals, 0.52 and 0.38) and 0.10 on
the mean over evals (0.78 +- 0.04), with flow-like instability (5 / 33 evals below 0.7 after 500k; flow 9 / 33,
the 0.14 arm 0 / 33). Deployed spread -> last-3 / mean: 0.007 -> 0.90 / 0.88, 0.072 -> 0.90 / 0.87, 0.109 -> 0.86 /
0.83, 0.138 -> 0.76 / 0.78; flow at 0.138 -> 0.74 / 0.69. The last 0.03 of spread costs more than the first 0.10,
and it is exactly where flow sits. So the amount of target spread explains about half of flow's antmaze deficit
on the mean over evals (0.10 of 0.19) and most of it on last-3 (0.14 of 0.16, with +- 0.15 across three seeds);
the remainder, about 0.09 on the mean, is specific to flow's target, the z -> action map the one-step policy
must match at alpha 10. Caveat: three seeds, and the last-3 figure hinges on one seed's late collapse; the mean
over evals is the sturdier statistic.

### 2.7 When is stochasticity needed? Stall analysis (`results/stuck/`)

Scene, 3 priors x 3 seeds x 5 checkpoints x 20 episodes; a step is "stalled" when the state's net
displacement over 20 steps is below a tenth of the dataset's typical per-step change.

| deployed policy | stalled fraction: all / failed / successful episodes | longest stall in failed episodes |
|---|---|---|
| flow as trained | 0.045 / 0.12 / 0.02 | 14 steps |
| flow at z=0 | 0.40 / 0.59 / 0.04 | 356 |
| MIP as trained | 0.36 / 0.58 / 0.03 | 350 |
| MIP + 0.1 noise | 0.044 / 0.11 / 0.01 | 20 |
| regression as trained | 0.29 / 0.55 / 0.03 | 329 |
| regression + 0.1 noise | 0.028 / 0.09 / 0.01 | 15 |

Stalling grows over checkpoints exactly as success declines (MIP 0.21 -> 0.44 stalled as 0.48 -> 0.35);
stochastic policies stay flat. Flow made deterministic stalls like the others, so this is a property of
deployment determinism, not the prior. The scene decline is a growth of closed-loop fixed points. Answer to
"when" (with the antmaze table below): when a deterministic closed loop reaches a fixed point that a different
action at the same state would escape (quasi-static manipulation, maze walls); not when the stall is physical
(antmaze) or rare (cube).

Pointmaze-large, same protocol (300 episodes per row; maze episodes are 1000 steps):

| deployed policy | success | stalled steps in failed episodes | longest stall | evals at exactly 0 (of 15) |
|---|---|---|---|---|
| flow as trained | 0.19 | 26% | 63 | 0 |
| flow at z=0 | 0.18 | 64% | 616 | 10 |
| MIP as trained | 0.10 | 52% | 459 | 13 |
| MIP + 0.5 noise | 0.33 | 24% | 61 | 0 |
| regression as trained | 0.00 | 43% | 387 | 15 |
| regression + 0.5 noise | 0.21 | 24% | 56 | 1 |

The maze collapses are stalls: a deterministic policy that commits to a wrong heading pushes into a wall for
hundreds of steps, so all 50 episodes fail; the same weights sampled or jittered are stuck for ~60 steps and never
give a zero eval. Flow at z=0 collapses like the deterministic priors. Noise on the deterministic checkpoints does
at least as well as flow's learned spread here.

Antmaze-large, same protocol (300 episodes per row; the third midway env, where the deterministic priors win;
state change measured on xy, since the ant's joint dims oscillate every step):

| deployed policy | success | stalled steps in failed episodes | longest stall | evals at exactly 0 (of 15) |
|---|---|---|---|---|
| flow as trained | 0.73 | 35% | 289 | 0 |
| flow at z=0 | 0.64 | 24% | 168 | 0 |
| MIP as trained | 0.93 | 54% | 474 | 0 |
| MIP + 0.14 noise | 0.91 | 59% | 554 | 0 |
| regression as trained | 0.88 | 38% | 292 | 0 |
| regression + 0.14 noise | 0.82 | 48% | 429 | 0 |

Antmaze failures are stalls too (a quarter to half of a failed episode's 1000 steps), but no deployment mode
changes them: noise of flow's size on the deterministic checkpoints leaves success and stalling where they were,
and flow at z=0 stalls no more than flow sampled. The ant gets stuck in a way a different action at the same
state does not undo (the xy metric cannot tell flipped from wedged; poses were not inspected), and stalling does
not track success over checkpoints here. So the condition for stochasticity to matter is not "does the policy
stall" but "does a perturbed action escape the stall": yes on scene and pointmaze, no on antmaze.

### 2.8 Off-support states (`results/perturb/`)

Much Ado's claim that iterative policies stay closer to the data manifold at unfamiliar states does not
transfer. At held-out states perturbed by 2 per-dim std, the flow prior's samples sit farther from nearby
dataset actions than MIP / regression (scene 1.96 vs 1.40 / 1.37; antmaze 2.27 vs 2.09 / 2.14) and the gap
widens with perturbation. This is not flow's sampling spread (0.035 at that scale). One-step policies drift
less and are nearly tied.

## 3. What we can say

1. **The original ordering holds on multimodal data.** On both pointmaze datasets flow ~ spread-matched MIP >
   stochastic MIP > MIP ~ regression, across seeds, in success and in reliability.
2. **The "near-tie on unimodal data" part failed, and we know why.** On scene flow wins by 0.33 although
   the data are unimodal; on antmaze the deterministic priors win by 0.16.
3. **The prior acts through two channels, not through distribution modeling.** (i) The stochasticity it
   gives the deployed one-step policy: it prevents closed-loop stalls (scene) and wrong-heading commitment
   (pointmaze), the stalls a perturbed action escapes; antmaze's physical stalls it cannot. (ii) Its distillation
   target: at a tight alpha on antmaze flow's target costs 0.16-0.20, of which isotropic spread of the same size
   explains about half on the mean over evals and most on last-3 (2.6b). The cost of spread is convex, near zero
   up to 0.11 and steep from 0.11 to 0.14, where flow sits; what remains, about 0.09 on the mean, is the shape
   of flow's target.
4. **Flow is not necessary; its spread is.** A deterministic MIP prior given flow's spread inside training ties
   flow on both mazes (medium 1.00 vs 1.00 with no eval below 0.92; large 0.14 vs 0.13, fewer collapses). On scene isotropic noise at flow's average spread
   recovers 40% of the gap, at 1.4x flow's spread about 70% (0.68 vs 0.77), and at 2x no more (0.63): isotropic
   noise plateaus 0.1 under flow there, so the last part of flow's scene advantage is the shape of its spread,
   not its size. On antmaze the converse: MIP given flow's exact spread loses 0.10-0.14 where flow loses 0.16-0.20,
   so most of what hurts flow there is the amount of spread it hands the distillation at alpha 10, and only the
   remainder is its shape. One knob, the spread the prior hands the distillation, moves success in both directions.
5. **Much Ado's on-manifold argument for iterative policies does not carry over to RL priors.**

Caveats to state in the report: published alpha for all priors on the midway envs (the sweep shows the
ranking is robust to it); alpha 3 on pointmaze chosen from flow's check on medium and carried to large;
pointmaze-large success is low for every arm; the spread-matched arm matches flow's mean spread, not its shape.

## 4. Figures for the report

- `results/midway/summary.png`, `results/midway/<env>.png`: midway grid and curves.
- `results/multimodality/multimodality.png`: the six datasets.
- `results/eval_sampling/mechanism.png`: sampling / noise interventions on four envs.
- `results/flowdet/*.png`: z=0 distillation arm.
- `results/pointmaze/curves.png`, `results/pointmaze/curves_large.png`: the multimodal regime.
- `results/smip/*.png`, `results/smip_t075/*.png`: stochastic MIP.
- `results/nmip/scene-play-singletask-v0.png`, `results/pointmaze/curves_large.png`,
  `results/nmip_std0.48/pointmaze-medium-navigate-singletask-v0.png`,
  `results/nmip_std0.18/antmaze-large-navigate-singletask-v0.png` (all antmaze arms, incl. noise 0.14 and 0.18):
  spread-matched MIP.
- `results/stuck/stuck_scene.png`, `results/stuck/stuck_pointmaze-large.png`: stall analysis.
- `results/perturb/perturb.png`: off-support test.

## 5. Open, not approved

- More antmaze seeds at noise 0.18 (3 runs, ~3 GPU-h) to tighten the +- 0.15 last-3, or a noise-0.16 arm to
  place the knee of the dose-response.
- Flow with fewer Euler steps at perturbed states (is the off-support drift compounding over the 10 steps?).
- Extra scene seeds (6 runs, ~8 GPU-h).
