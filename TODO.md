# TODO — midway report due Wed Nov 18, 11:59 PM

Status as of Sun Nov 16: repo = unmodified FQL (verified identical to upstream e8cd16e)
+ Modal entrypoint. No prior code, no runs yet.

## 1. Implementation (Sun)

- [x] `agents/fql_prior.py`: copy of `fql.py` (upstream style); config `prior` in {flow, mip, regression},
      `mip_t=0.9`. Edited `actor_loss` (prior loss, paper Eq. 4.4 for MIP) and `compute_flow_actions`.
      `agents/fql.py` untouched.
      - verify: `prior=flow` gives the same loss as the `fql` agent on the same batch + RNG.
- [x] One loss convention for all priors (FQL style: `jnp.mean` over elements). Noted in module docstring.
- [x] Register `fql_prior` in `agents/__init__.py`.
- [x] Log `prior_spread` and `onestep_spread` (std of actions across noise samples at fixed obs).
      - verify: MIP and regression spread ≈ 0, flow spread > 0.
- [x] Local CPU check (synthetic data, `.venv`): flow == fql on all losses; MIP/regression spread = 0;
      200 updates per prior finite.

## 2. Infrastructure (Sun/Mon)

- [x] `modal_app.py`: batch entrypoint that `train.spawn`s a list of (env, prior, seed) in parallel.
      Single-run path unchanged. Workspace cap is 10 concurrent GPUs (18 runs = ~2 batches, ~3-6 h
      wall-clock total); check nobody else in the workspace is using slots before launching.
- [x] `jax.devices()` printed at the start of every Modal run (smoke run: 78 it/s, cuda plugin installed).
- [x] Modal smoke test: MIP on cube-single, 20k steps: no NaNs, prior_spread = 0, 66% success at 20k,
      2 checkpoints + flags.json on the volume (`exp/fql/smoke/sd000_20261117_040542`).
- [ ] Decide wandb mode for real runs (online via `USE_WANDB=1` makes plotting easier).
- [x] `--save_interval=100000` is the batch default: 10 checkpoints per 1M-step run, ~20 MB each,
      saved to `/vol/exp/...` next to `flags.json`.

## 3. Experiments (Mon → Tue) — ask before launching each wave

- [ ] Wave 1: cube-single, 3 priors, seed 0, 1M steps, `--agent.alpha=300`.
      Flow prior doubles as the FQL reproduction check.
- [ ] Wave 2: antmaze-large-navigate (`--agent.alpha=10 --agent.q_agg=min`) and
      scene-play (`--agent.alpha=300`), 3 priors, seed 0.
- [ ] Wave 3: seeds 1 and 2 for everything (18 runs), as soon as wave 1 looks healthy.
- [ ] Record GPU-hours per run from the Modal dashboard.
- [ ] Optional, only if waves 1-3 are launched by Mon morning: cube-single at alpha ∈ {100, 1000}
      for each prior (6 runs), to see whether the prior gap moves with alpha.

## 4. Analysis (Tue)

- [ ] Plot script: eval return vs. step, one line per prior, per env; table of final scores.
- [ ] Spread plot: `prior_spread` / `onestep_spread` over training, per prior.
- [ ] Minimal action-support analysis on the seed-0 final checkpoints of all three envs: at held-out
      states, spread of sampled actions and k-NN distance to dataset actions at nearby states, per
      prior and for the one-step policy. Cube-single is the near-unimodal baseline; scene and antmaze
      are where differences should appear. (Q comparison and perturbed states: after midway.)

## 5. Report (Tue night → Wed)

- [ ] Draft per rubric: progress & technical work with plots, takeaways box, datasets & compute,
      updated plan / risks, team contributions, reflection.
- [ ] Say explicitly: alpha is FQL's published value for every prior, not tuned per prior;
      alpha is not comparable across envs without `normalize_q_loss`.
- [ ] Say explicitly: MIP/regression samplers are deterministic, so the one-step policy is
      distilled toward one action per state (expected, not a bug).
- [ ] Fold in Kshitiz's reply if it arrives; otherwise note the regression-baseline interpretation
      is our assumption.

## Post-midway (feedback received Nov 29: 20/20)

TA comment: plain regression inside FQL is the intended baseline (confirmed); the scene-play
early-success-then-decline is interesting; rollout-state analysis "makes sense here".
Dates: video Dec 1, poster Dec 2/4, final report Dec 8.

- [x] Per-prior alpha sweep (done before midway; ranking unchanged).
- [x] Training-log diagnostics, scene + antmaze (`analysis/plot_diag.py midway <envs>`,
      `results/midway/<env>_diag.png`). Critic Q on data, Q(one-step) - Q(data), TD loss, held-out
      one-step MSE and distill loss are all near-identical across priors on both envs while eval
      success diverges. So the scene decline (and the antmaze flow deficit) is invisible at dataset
      states; only held-out MSE differs (flow higher, since it samples a spread), as expected.
- [x] Dataset multimodality, scene + antmaze (`analysis/multimodality.py`, `results/multimodality/`;
      datasets downloaded to a scratch dir, not in the repo). k=10 nearest training states per
      held-out state. Local action std / global std: scene 0.37, antmaze 0.39. Centroid gap (neighbor
      mean to nearest neighbor action, / NN spacing; >1 means the mean lies between clusters):
      scene 0.81 (2% of states > 2), antmaze 0.66 (0%), single-Gaussian null 0.61-0.62. Same picture
      at k=5 and k=20. Read: antmaze is unimodal at the single-step level; scene is mostly unimodal
      with a small multimodal tail. Not the large difference the hypothesis assumed.
- [x] Rollout-state action support on scene (TA-endorsed): `analysis/action_support.py --rollout_episodes 10`
      on all 9 scene runs, ckpts 100k..1M; `analysis/plot_rollout.py` ->
      `results/action_support/rollout_scene-play-singletask-v0.png`. Result: visited states are slightly
      farther from the data than held-out states (2.0-2.4 vs 1.99) for ALL priors, with no prior
      consistently farther; one-step action distance to nearby dataset actions and Q(one-step) minus
      Q(nearest dataset action) overlap across priors at every checkpoint and do not grow as MIP /
      regression decline. So the decline is not off-support drift or critic exploitation at visited
      states either. Caveat: metrics are averaged over all visited states; failure episodes may be a
      minority that the mean hides.
- [x] cube-single added to `multimodality.py` (centroid gap: scene 0.81 > cube 0.73 > antmaze 0.66,
      null 0.61). Cube does not cleanly separate from scene.
- [x] Checked how the two reference papers measured multimodality. FQL: not measured at all (one
      sentence asserting manipulation data is "highly multimodal"; ablations cover alpha, Q agg, flow
      steps, time distribution only). Much Ado Sec. 3.2: (A) t-SNE of sampled actions at hand-picked
      ambiguous states, (B) evaluate the flow policy with z=0 / z~N(0,I) / mean over 64 z, (C) retrain
      on a dataset re-collected with a deterministic (z=0) flow expert. Their explanation for the
      absence of state-level multimodality (high-dim observations resolve the ambiguity) matches our
      k-NN result on cube / scene / antmaze.
- [x] Evidence B inside FQL (`analysis/eval_sampling.py`, `analysis/plot_eval_sampling.py`,
      `results/eval_sampling/`): scene flow checkpoints 200k..1M, z stochastic / zero / mean(32 z),
      50 episodes each, 3 seeds. Mean success over checkpoints: 0.77 / 0.41 / 0.48; the drop holds at
      every checkpoint and seed; at 1M the deterministic modes land in the MIP / regression range.
      So, unlike BC (Much Ado), FQL's flow-distilled one-step policy needs its sampling at deployment.
      First mechanism-level signal: part of flow's scene advantage may be deployment-time
      stochasticity (MIP / regression one-step spread is ~0.004 vs flow's ~0.06).
- [x] Direct test of that: MIP and regression scene checkpoints evaluated with Gaussian action noise at
      deployment (`--modes stochastic,noise0.05,noise0.1`; `results/eval_sampling/`). Mean success
      over checkpoints 200k..1M, 3 seeds: MIP 0.42 -> 0.59 -> 0.71, regression 0.54 -> 0.69 -> 0.77,
      vs flow stochastic 0.77. So deployment-time stochasticity recovers most or all of the scene gap.
      Combined with flow at z=0 / mean-z dropping to the MIP / regression range, the mechanism on
      scene is: FQL's flow arm wins because its deployed one-step policy is stochastic, not because
      the prior models the data distribution (the data is unimodal) and not because of a better
      regularization target during training. Caveat: noise 0.1 exceeds flow's spread (~0.06); 0.05
      already recovers about half the gap. Report this as the central finding.
- [ ] For the report: one combined figure (flow stochastic / zero / mean; MIP and regression
      stochastic / +0.05 / +0.1) from the three `results/eval_sampling/*.png` panels.
- [x] Antmaze mirror test (`results/eval_sampling/*antmaze*`, 3 seeds): action noise on MIP /
      regression has no effect (0.92 -> 0.91, 0.87 -> 0.87); flow at z=0 / mean-z is 0.61 / 0.62 vs
      0.74 stochastic averaged over checkpoints but equal at 1M (0.81 / 0.80 / 0.79). So on antmaze
      deployment stochasticity is irrelevant in both directions, and flow's deficit (0.74 vs 0.92) is
      a training-time effect of distilling toward a spread-out flow target (spread 0.14) at alpha=10.
      Story for the report: the prior acts through two channels, (i) the stochasticity it hands the
      deployed one-step policy, which explains scene, and (ii) the regularization target it gives
      during training, which explains antmaze. Neither is "modeling the data distribution".
- [x] Option 2 (flow prior, distill toward z=0 only; `--agent.distill_z=zero`) on antmaze, 3 seeds
      (`results/flowdet/`): last-3 success 0.94 +- 0.01 vs flow 0.74, MIP 0.90, regression 0.93.
      Channel (ii) confirmed: with one target per state the flow prior is as good as the deterministic
      priors, so flow's antmaze deficit is entirely the spread of its distillation target. Scene arm:
      0.46 +- 0.17 (peak 0.89 then decline), i.e. the MIP / regression range, as the z=0 eval
      predicted. Figures: `results/flowdet/{antmaze,scene}*.png` (via `analysis/plot_curves.py`).
- [x] Cube sampling-mode eval, 3 seeds: no effect in either direction (flow 0.97 / 0.94 / 0.97; MIP
      0.94 -> 0.93; regression 0.88 -> 0.90). The tie case is insensitive to deployment stochasticity.
- [x] Pointmaze sampling-mode eval on the alpha=10 checkpoints, seed 0: flow 0.41 -> 0.09 (z=0) /
      0.06 (mean-z), so flow@10's failure was not its spread; MIP 0.60 -> 0.94 and regression
      0.78 -> 0.93 with noise 0.5 (= the dataset's action spread). Deployment noise turns the bistable
      deterministic priors into near-perfect policies on the multimodal dataset.
      Mechanism table now covers 4 envs (`results/eval_sampling/mechanism.png`): stochasticity helps
      on scene and pointmaze, is irrelevant on cube and antmaze; the training-target spread hurts on
      antmaze (option 2) and is irrelevant on cube.
- [x] Stochastic MIP (method arm, `--agent.mip_sample_noise=True`: the second step is fed
      t* a0 + (1 - t*) z, Much Ado's two-step variant) on scene + antmaze, 3 seeds (`results/smip/`):
      scene last-3 0.58 +- 0.14 (MIP 0.43, flow 0.77), antmaze 0.90 +- 0.04 (= MIP 0.90). Its one-step
      spread is 0.038 on scene (flow 0.060): the second step contracts the 0.1 z it is fed, so it
      injects about two-thirds of flow's stochasticity and recovers a bit under half of flow's scene
      gain, at MIP's two-evaluation cost. Antmaze unchanged, as predicted (channel (ii) is what hurts
      there, and a spread of 0.08 at alpha=10 does not). Positive but partial; a larger (1 - t*) or
      deployment noise (0.1 recovered the full gap in the eval) is the next knob. Figures:
      `results/smip/<env>.png`.
- [x] Stochastic MIP on cube (published alpha) and pointmaze (alpha 3), 3 seeds each (`results/smip/`):
      cube last-3 0.98 +- 0.02 vs MIP 0.89 (checkpoint averages 0.96 vs 0.94: a small positive, inside the
      tie band). Pointmaze: no exact-0.00 eval in 60 (deterministic MIP 1 / 19, regression 3 / 19), mean
      over evals 0.96 (MIP 0.88, regression 0.79, flow 1.00), occasional partial dips remain, spread 0.11
      vs flow 0.48. Reliability on the multimodal dataset tracks the deployed policy's spread:
      0.005 -> collapses to 0, 0.11 -> dips, 0.48 -> perfect at every eval. Deployment stochasticity again.
- [x] Multimodality of pointmaze-large / giant-navigate (`results/multimodality/`): centroid gap 1.03 / 1.02
      with 7.9% / 9.6% of states > 2, local/global action std 0.80 / 0.79, i.e. the same hidden-goal
      multimodality as medium (0.98, 7.4%) on a harder maze.
- [x] pointmaze-large-navigate at alpha 3, seed 0 (`results/pointmaze/curves_large.png`): below the ceiling
      and strongly separated. Flow mean over evals 0.14 (best 0.38, nonzero at 16/19 evals, spread 0.50);
      MIP 0.03 (0.60 once, else 0.00); regression 0.00 everywhere. The hypothesis ordering holds where the
      endpoint is not saturated, but all arms are low, alpha 3 is untested here, and it is one seed.
- [x] pointmaze-large follow-ups (Nov 29 15:12): seeds 1-2 for the 3 priors and stochastic MIP seed 0.
      Three seeds, mean over evals from 100k: flow 0.13 +- 0.05 (nonzero at 47/57 evals, spread 0.50), MIP
      0.04 +- 0.01 (4/57, isolated spikes of 0.5-0.6), regression 0.01 +- 0.01 (1/57); stochastic MIP seed 0
      0.11 (10/19, spread 0.10). The ordering flow > stochastic MIP > MIP > regression holds below the ceiling
      and the zero-eval rate follows deployed spread. No flow seed is at 0, so the flow alpha check (1 and 10)
      stays skipped.
- [x] Stochastic MIP with t*=0.75 on scene, 3 seeds (`results/smip_t075/`): 0.36 +- 0.05, below MIP (0.43)
      and t*=0.9 stochastic (0.58). Deployed spread halved to 0.015 (t*=0.9: 0.038): a second step trained
      on 0.25 z denoises harder, so more input noise gives less output noise. Success tracks the deployed
      spread (0.015 / 0.038 / 0.060 -> 0.36 / 0.58 / 0.77), but t* is the wrong knob: it changes the prior
      too. Deployment-time noise is the direct knob (MIP + 0.1: 0.71). Report as a negative with a reason.
- [x] Is our null result just a lack of multimodality? Yes in the sense that none of the three
      midway datasets is multimodal at the state level, so the hypothesis was never tested where it
      bites. `pointmaze-medium-navigate-v0` is: obs is 2-D position only, local/global action std
      0.79 (vs 0.33-0.39), centroid gap 0.98 with 7.4% of states > 2 (vs <= 2%); added to
      `results/multimodality/`. FQL published no pointmaze hyperparameters; smoke test uses
      antmaze's navigation flags (alpha=10, q_agg=min).
- [x] pointmaze-medium-navigate seed 0, 3 priors, 1M steps, alpha=10 / q_agg=min borrowed from antmaze
      (`results/pointmaze/`). Hypothesis prediction fails: flow is the worst arm (last-3 0.31, best
      0.76) and its one-step spread (0.51) equals the dataset's local action std, i.e. the deployed
      policy inherits the random-goal headings. MIP / regression reach 0.8-1.0 but are bistable
      (evals alternate with exact 0.00: one committed heading per state, right or wrong everywhere).
      Reading: on genuinely multimodal data, a flow prior under FQL's distillation hands the one-step
      policy too much stochasticity at this alpha; the deterministic priors commit to one mode and the
      critic sometimes picks the right one. Consistent with the scene mechanism (stochasticity is the
      lever) but in the opposite direction. One seed, alpha untuned: do not over-read.
- [x] Pointmaze flow alpha check, seed 0 (`results/pointmaze/.../flow/alpha{1,3}/`): alpha=3 gives
      1.00 at every eval from 100k on, with one-step spread 0.49 (fully stochastic deployed policy);
      alpha=1 is bistable (7/20 zeros); alpha=10 was the 0.31 arm. The alpha=10 pointmaze result was a
      constraint artifact. On the one genuinely multimodal dataset, a flow prior at a sane alpha is
      perfect while keeping its stochasticity, and the deterministic priors at alpha=10 were bistable.
- [x] Pointmaze alpha=3 set (mip + regression seed 0, flow seeds 0-2; `results/pointmaze/curves.png`):
      flow 1.00 +- 0.00 last-3, 1.00 at 56 of 57 evals from 100k, one-step spread 0.47-0.49 (fully
      stochastic). MIP 1.00 and regression 0.98 last-3 while deterministic (spread 0.005), so a fairly
      tuned deterministic prior also solves the multimodal dataset; but they collapse to exact 0.00 at
      1 / 3 of 19 evals (mean over evals 0.88 / 0.79 vs 1.00): the committed one-step policy picks the
      wrong heading everywhere, intermittently. Endpoint tie, reliability gap. Consistent with the
      mechanism story: deployed-policy stochasticity, not distribution modeling per se; the stochastic
      MIP pointmaze runs (in flight) test whether injected noise removes the collapses.
- [x] MIP / regression seeds 1-2 at alpha=3 on pointmaze. Three-seed reliability table (19 evals per seed
      from 100k): flow last-3 1.00, mean over evals 1.00, 0/57 collapses; stochastic MIP 0.93, 0.96, 0/57;
      MIP 0.82 +- 0.14, 0.89, 2/57; regression 0.83 +- 0.13, 0.86, 4/57. Collapses are ~5% of evals for the
      deterministic arms (seed 0 overstated them), and the last-3 now separates flow from them too.
- [x] Stall analysis for the scene decline (`analysis/stuck.py`, `results/stuck/stuck_scene.png`; 3 priors x
      3 seeds x 5 ckpts x 20 episodes, 20-step windowed stall metric). Deterministic one-step policies (mip,
      regression as trained, flow at z=0) stall on 29-40% of steps, 55-59% in failed episodes with mean longest
      stalls of 330-356 of 750 steps; stochastic ones (flow as trained, mip / regression + 0.1 noise) 3-5%,
      longest 14-20. Stalling grows over checkpoints exactly as success declines (mip 0.21 -> 0.44 stalled,
      0.48 -> 0.35 success); stochastic policies stay flat. Flow made deterministic stalls like the others, so
      this is a property of deployment determinism, not the prior. Answers "when is stochasticity needed":
      when a deterministic closed loop can reach a fixed point (quasi-static manipulation, maze walls) and
      the dynamics do not perturb it for you (antmaze's do; cube rarely reaches one).
- [x] Stall analysis on pointmaze-large (`results/stuck/stuck_pointmaze-large.png`, 300 episodes per config): the maze
      collapses are stalls. Deterministic policies (mip, regression as trained, flow at z=0) stall on 43-64% of
      failed-episode steps with longest stalls of 387-616 of 1000 and hit exactly 0 at 10-15 of 15 seed x checkpoint
      evals; sampled or jittered ones stall 24-26% (~60 steps) with 0-1 zero evals. 0.5 action noise at deployment
      lifts mip / regression to 0.33 / 0.21, at or above flow's 0.19 under the same protocol: unstructured noise on a
      committed heading does at least as well as flow's learned spread on this maze (eval-time; `nmip` tests it in training).
- [x] Experiments 1-2 (Nov 29 evening, see EXPERIMENTS.md). Spread-matched MIP (`--agent.mip_noise_std` = flow's
      one-step spread: 0.5 on pointmaze-large, 0.06 on scene; `results/nmip/`), 3 seeds each. Pointmaze-large: ties
      flow, 0.14 +- 0.01 vs 0.13 +- 0.05 mean over evals, 4 vs 10 zero evals of 57, spread 0.41 vs 0.50. Scene: 0.56
      +- 0.07 last-3 vs flow 0.77, the stochastic-MIP level (0.58), with spread 0.051 vs flow's 0.060; isotropic noise
      needs ~1.7x flow's average spread (0.1 at deployment: 0.71) to match flow there. Stochastic MIP seeds 1-2 on
      pointmaze-large: 3-seed mean over evals 0.09 +- 0.02, 32 / 57 zeros, between MIP and flow as predicted.
      Reading: flow's advantage is the spread it hands the deployed policy; on the maze any noise of that size does
      the job, on scene flow's data-shaped spread is more efficient per unit than isotropic noise but not irreplaceable.
- [x] Spread-matched MIP on scene with noise 0.1 inside training, 3 seeds (Nov 29, `results/nmip_std0.1/`):
      last-3 0.68 +- 0.08, mean over evals 0.66 +- 0.03, spread 0.085 (1.4x flow's). Recovers about three quarters
      of the scene gap (the 0.06 arm: 40%) and lands just under flow (0.77 / 0.75); success is monotone in spread
      across the MIP arms. Isotropic noise is less efficient per unit than flow's data-shaped spread but keeps
      catching up; whether more of it closes the rest is untested.
- [x] Four follow-ups approved by Daniel Nov 30 ~00:50, run overnight unattended (~10 GPU-h), all done by 02:30:
      antmaze spread-matched MIP (noise 0.14) 0.86 vs MIP 0.90 / flow 0.74, read then as 'flow-sized target spread
      explains at most a quarter of flow's antmaze deficit' (retracted by the 0.18 arm, next item); pointmaze-medium spread-matched MIP (noise 0.48) 1.00, ties flow at
      the ceiling; scene noise 0.15 0.63, a plateau 0.1 under flow (the rest of the gap is the shape of flow's
      spread); antmaze stall analysis: failures are stalls but no deployment mode changes them. Details and
      predictions-vs-outcomes in EXPERIMENTS.md, tables in MILESTONES.md.
- [x] Antmaze spread-matched MIP at noise 0.18, 3 seeds (approved and run Nov 30 11:52-14:06, `results/nmip_std0.18/`,
      ~2.9 GPU-h): deployed spread 0.138, exactly flow's (the 0.14 arm stopped at 0.109 because of clipping). Last-3
      0.76 +- 0.15 (one seed collapses on its last two evals), mean over evals 0.78 +- 0.04; flow 0.74 / 0.69, the 0.14
      arm 0.86 / 0.83, MIP 0.90 / 0.88. The cost of isotropic spread is steep between 0.11 and 0.14, so the amount of
      spread explains about half (mean) to most (last-3) of flow's antmaze deficit; the rest, ~0.09 on the mean, is the
      shape of flow's target. Claims 3(ii) and 4 in MILESTONES.md revised accordingly.
- [x] Perturbed-state analysis (`action_support.py --perturb_std`, `results/perturb/`, 1M ckpts,
      3 seeds, scene + antmaze, std in {0, 0.5, 1, 2}): Much Ado's manifold-adherence claim does NOT
      carry over to FQL priors. The flow prior's samples drift from nearby dataset actions FASTER than
      MIP / regression as states go off-support (scene at std 2: 1.96 vs 1.40 / 1.37; antmaze 2.27 vs
      2.09 / 2.14), and the gap widens with perturbation. One-step policies drift less and are nearly
      tied. Caveat: flow's distance includes its sampling spread (0.02 of the gap at std 0). Report as
      "no on-manifold advantage for the flow prior in RL".
- [ ] Extra seeds on scene only (6 runs, ~8 GPU-h), decide after the rollout-state result.
- [ ] Dropped for time: multimodality dial dataset; new tasks; wall-clock comparison; MIP w/o noise.

## Housekeeping

- [ ] Commit the uncommitted CLAUDE.md edits.
- [ ] `Archive.zip` at repo root is a snapshot of the repo itself; delete or gitignore it.
