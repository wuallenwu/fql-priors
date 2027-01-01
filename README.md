# fql-priors

Deep Reinforcement Learning and Control (10-703) F26 Final Project by Daniel Guo and Allen Wu.

We compare the effects of three behavior priors inside [Flow Q-Learning](https://github.com/seohongpark/fql): flow, MIP
and regression. The code builds on the official FQL code, which is under the MIT license in [LICENSE](LICENSE). The MIP
prior follows [Much Ado About Noising](https://github.com/simchowitzlabpublic/much-ado-about-noising).

## Layout

- `agents/fql_prior.py` is FQL with a `--agent.prior={flow,mip,regression}` flag. Its `get_config` also holds the MIP
  and distillation variants. `agents/fql.py` is the unmodified original, and `diff agents/fql.py agents/fql_prior.py`
  shows every change.
- `modal_app.py` has the Modal entrypoints for training, `main` and `batch`, and one entrypoint for each compute script
  and for the D4RL and robomimic converters.
- `EXPERIMENTS.md` logs every Modal run with its flags, result path and outcome.
- `results/` holds the CSVs fetched from those runs.
- `report.pdf` is the final report and `poster.pdf` is the poster. Their LaTeX sources are not in the repo. The report
  source is on Overleaf, and the poster source is in the git history.

## Analysis scripts

All scripts are in `analysis/`. Each script's docstring has its exact command line.

### Compute scripts

These scripts run on Modal through `modal_app.py::<name>`. Each one reads checkpoints or datasets and writes a CSV.

| Script | Measures |
|---|---|
| `action_support.py` | Spread of the prior and the one-step policy, distance to nearby dataset actions, and Q of sampled and dataset actions |
| `eval_sampling.py` | Success of the one-step policy under each noise-sampling mode |
| `stuck.py` | Closed-loop stalls, as the stuck fraction and the stall sites, with optional test-time noise |
| `stall_sites.py` | Whether maze stalls happen at forks or in corridors, and the dataset multimodality at the stall sites |
| `q_accuracy.py` | Critic Q compared with the deployed policy's actual return over training |
| `multimodality.py` | Per-state action multimodality of a dataset, as the centroid gap of the k nearest neighbors' actions |

`common.py` has the code that these scripts share: run and checkpoint loading, the nearest-neighbor search, the
centroid gap, the one-step noise modes and CSV writing.

### Dataset converters and fetching

`d4rl_to_npz.py`, `robomimic_to_npz.py` and `pusht_to_npz.py` convert datasets to the `<name>.npz` files that
`multimodality.py` reads. `fetch_results.py` downloads the CSVs of a run group from the Modal volume into `results/`.

### Plot scripts

The plot scripts run locally and read `results/`. `plot_eval.py` also holds the shared `PRIORS`, `COLORS`, `load`,
`read_evals` and `last3`. `last3` gives the score of a run, the mean success of its last 3 evaluations.

| Script | Figure |
|---|---|
| `plot_report_main.py` | Report figure `main_results.pdf`, with multimodality above the final success of each prior |
| `plot_report_spread.py` | Report figure `spread_matched.pdf`, with success against deployed spread. Its numbers are copied from `EXPERIMENTS.md`. |
| `plot_stall_sites.py` | Report and slides figure `stall_sites.pdf`, with the stall sites on pointmaze-large |
| `plot_summary_all.py` | Poster figure `summary_all.pdf`, with the final success on all five environments |
| `plot_curves.py` | Learning curves for each environment, for one or more run groups |
| `plot_eval.py` | Success and spread curves for each environment in one run group, and a score table |
| `plot_summary.py` | Midway report figure, with the final success on the three midway environments |
| `plot_alpha.py` | Success across the alpha sweep |
| `plot_diag.py` | Training diagnostics from `train.csv` |
| `plot_eval_sampling.py`, `plot_mechanism.py` | Results of `eval_sampling.py` |
| `plot_stuck.py` | Results of `stuck.py` |
| `plot_rollout.py`, `plot_perturb.py` | Rollout and perturbation results of `action_support.py` |
