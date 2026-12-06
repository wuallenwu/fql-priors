"""Stall analysis: does a deterministic one-step policy get stuck in closed loop? (scene-decline follow-up)

For each checkpoint and deployment mode (same modes as eval_sampling.py: stochastic, zero, noise<s>; plus fixedz, one
z ~ N(0, I) drawn per episode and held, stallnoise<s>, action noise of std s only on steps where the windowed test
below says the last `window` steps were stalled, and movenoise<s>, the complement: noise on every other step), run
episodes and record per episode:
  success        info['success'] at the last step
  length         steps
  stuck_frac     fraction of steps whose standardized state change is below `stuck_eps` x the dataset's median
                 per-step change (the policy is not moving the state)
  longest_stuck  longest run of consecutive such steps
  stuck_frac_w   same with a window: fraction of steps t whose net standardized displacement over the next
                 `window` steps is below `stuck_eps` x window x that median (robust to action-noise jitter)
  longest_stuck_w  longest run of such windowed steps
  act_change     mean standardized change of the action between consecutive steps (0 = repeating the same action)
  noise_frac     fraction of steps on which stallnoise<s> / movenoise<s> added noise (0 for the other modes)
  stall_obs      observation (the --dims) at the start of the longest windowed stall, space-separated (empty if none)
  visit_obs      observation at one uniformly random step of the episode (control for stall_obs)
One CSV row per (run, checkpoint step, mode, episode). `--dims` restricts the state-change measure to those
observation dims (0,1 = xy on antmaze, whose joint / velocity dims oscillate every step and swamp the metric).

    python analysis/stuck.py --runs '/vol/exp/fql/midway/scene-play-singletask-v0/mip/sd*' --modes stochastic,noise0.1 --out out.csv
"""

import argparse
import csv
import glob
import json
import os

import jax
import jax.numpy as jnp
import ml_collections
import numpy as np

from agents import agents
from envs.env_utils import make_env_and_datasets
from utils.evaluation import evaluate
from utils.flax_utils import restore_agent

p = argparse.ArgumentParser()
p.add_argument('--runs', nargs='+', required=True, help='run dirs (globs ok), each with flags.json + params_*.pkl')
p.add_argument('--steps', default='200000,400000,600000,800000,1000000')
p.add_argument('--modes', default='stochastic')
p.add_argument('--num_episodes', type=int, default=20)
p.add_argument(
    '--stuck_eps', type=float, default=0.1, help='stuck if state change < eps x dataset median per-step change'
)
p.add_argument('--window', type=int, default=20)
p.add_argument('--dims', default='', help='observation dims for the state-change metric, e.g. 0,1 (default: all)')
p.add_argument('--out', required=True)
args = p.parse_args()
dims = [int(i) for i in args.dims.split(',')] if args.dims else slice(None)

runs = sorted(d for pat in args.runs for d in glob.glob(pat))
by_env = {}
for d in runs:
    with open(f'{d}/flags.json') as f:
        flags = json.load(f)
    by_env.setdefault(flags['env_name'], []).append((d, flags))


@jax.jit
def onestep(agent, observations, noises):
    return agent.network.select('actor_onestep_flow')(observations, noises)


class Sampler:
    """Stands in for the agent in evaluate(): same sample_actions signature, fixed noise strategy.

    reset() is called at each env.reset (see OnReset) to start a new episode's state (fixed z, stall history).
    """

    def __init__(self, agent, mode, stall_thresh):
        self.agent, self.mode, self.stall_thresh = agent, mode, stall_thresh
        self.rng = np.random.default_rng(0)
        self.noise_counts = []

    def reset(self):
        self.z = self.rng.standard_normal(self.agent.config['action_dim']).astype(np.float32)
        self.history = []
        self.noise_counts.append(0)

    def sample_actions(self, observations, seed=None, temperature=0.0):
        obs = jnp.asarray(observations)
        shape = (*obs.shape[:-1], self.agent.config['action_dim'])
        if self.mode == 'stochastic':
            a = onestep(self.agent, obs, jax.random.normal(seed, shape))
        elif self.mode == 'zero':
            a = onestep(self.agent, obs, jnp.zeros(shape))
        elif self.mode == 'fixedz':
            a = onestep(self.agent, obs, jnp.asarray(self.z))
        elif self.mode.startswith(('stallnoise', 'movenoise')):
            # Same windowed test as stuck_frac_w, on the last `window` observed states.
            z_seed, eps_seed = jax.random.split(seed)
            a = onestep(self.agent, obs, jax.random.normal(z_seed, shape))
            self.history.append(np.asarray(observations)[dims])
            W = args.window
            stalled = len(self.history) > W and np.linalg.norm((self.history[-1] - self.history[-1 - W]) / obs_sd) < (
                self.stall_thresh
            )
            prefix = 'stallnoise' if self.mode.startswith('stallnoise') else 'movenoise'
            if stalled == (prefix == 'stallnoise'):
                a = a + float(self.mode[len(prefix) :]) * jax.random.normal(eps_seed, shape)
                self.noise_counts[-1] += 1
        elif self.mode.startswith('noise'):
            z_seed, eps_seed = jax.random.split(seed)
            a = onestep(self.agent, obs, jax.random.normal(z_seed, shape))
            a = a + float(self.mode[len('noise') :]) * jax.random.normal(eps_seed, shape)
        else:
            raise ValueError(self.mode)
        return jnp.clip(a, -1, 1)


class OnReset:
    """Env wrapper that calls fn() before every reset, so the sampler knows when an episode starts."""

    def __init__(self, env, fn):
        self.env, self.fn = env, fn

    def reset(self, **kwargs):
        self.fn()
        return self.env.reset(**kwargs)

    def __getattr__(self, name):
        return getattr(self.env, name)


def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def longest_start(mask):
    """Index where the longest run of True starts (None if no True)."""
    best, start, cur = 0, None, 0
    for t, m in enumerate(mask):
        cur = cur + 1 if m else 0
        if cur > best:
            best, start = cur, t - cur + 1
    return start


def fmt_obs(o):
    return ' '.join(f'{x:.4f}' for x in o)


rows = []
for env_name, env_runs in by_env.items():
    _, eval_env, train, _ = make_env_and_datasets(env_name)
    ex_obs, ex_act = train['observations'][:1], train['actions'][:1]
    # jnp std: numpy's float32 .std() is off by up to 70x on tiny-variance dims (see action_support.py).
    obs_sd = np.asarray(jnp.asarray(train['observations'][:, dims]).std(0)) + 1e-6
    act_sd = np.asarray(jnp.asarray(train['actions']).std(0)) + 1e-6
    sub = np.random.default_rng(0).choice(train.size, 100_000, replace=False)
    median_change = float(
        np.median(
            np.linalg.norm(
                (train['next_observations'][sub][:, dims] - train['observations'][sub][:, dims]) / obs_sd, axis=1
            )
        )
    )
    print(
        f'{env_name}: dataset median per-step state change {median_change:.3f} (standardized, dims {args.dims or "all"}); '
        f'stuck below {args.stuck_eps * median_change:.3f}',
        flush=True,
    )
    site_rng = np.random.default_rng(0)
    for d, flags in env_runs:
        config = ml_collections.ConfigDict(flags['agent'])
        agent = agents[config['agent_name']].create(flags['seed'], ex_obs, ex_act, config)
        for step in args.steps.split(','):
            if not os.path.exists(f'{d}/params_{step}.pkl'):
                continue
            agent = restore_agent(agent, d, step)
            for mode in args.modes.split(','):
                sampler = Sampler(agent, mode, args.stuck_eps * args.window * median_change)
                _, trajs, _ = evaluate(sampler, OnReset(eval_env, sampler.reset), num_eval_episodes=args.num_episodes)
                for i, traj in enumerate(trajs):
                    obs = np.asarray(traj['observation'])[:, dims]
                    acts = np.asarray(traj['action'])
                    change = np.linalg.norm(np.diff(obs, axis=0) / obs_sd, axis=1)
                    stuck = change < args.stuck_eps * median_change
                    W = args.window
                    disp = np.linalg.norm((obs[W:] - obs[:-W]) / obs_sd, axis=1) if len(obs) > W else np.zeros(0)
                    stuck_w = disp < args.stuck_eps * W * median_change
                    t0 = longest_start(stuck_w)
                    rows.append(
                        {
                            'env': env_name, 'prior': config['prior'], 'alpha': config['alpha'], 'seed': flags['seed'],
                            'step': int(step), 'mode': mode, 'episode': i, 'success': float(traj['info'][-1]['success']),
                            'length': len(obs), 'stuck_frac': float(stuck.mean()), 'longest_stuck': longest_run(stuck),
                            'stuck_frac_w': float(stuck_w.mean()) if len(stuck_w) else 0.0,
                            'longest_stuck_w': longest_run(stuck_w),
                            'act_change': float(np.linalg.norm(np.diff(acts, axis=0) / act_sd, axis=1).mean()),
                            'noise_frac': sampler.noise_counts[i] / len(obs),
                            'stall_obs': fmt_obs(obs[t0]) if t0 is not None else '',
                            'visit_obs': fmt_obs(obs[site_rng.integers(len(obs))]), 'run': d,
                        }
                    )  # fmt: skip
                r = rows[-args.num_episodes :]
                print(
                    f'{d} step {step} {mode}: success {np.mean([x["success"] for x in r]):.2f} '
                    f'stuck_frac {np.mean([x["stuck_frac"] for x in r]):.3f} longest {np.mean([x["longest_stuck"] for x in r]):.1f} '
                    f'windowed {np.mean([x["stuck_frac_w"] for x in r]):.3f} / {np.mean([x["longest_stuck_w"] for x in r]):.1f}',
                    flush=True,
                )

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f'wrote {len(rows)} rows to {args.out}')
