"""Evaluate a checkpoint's one-step policy under different noise-sampling strategies (Much Ado, Sec. 3.2 Evidence B).

Modes: stochastic (z ~ N(0, I), FQL's default), zero (z = 0), mean (average of the one-step outputs over n_noise
z draws, then clipped), noise<s> (stochastic z plus Gaussian action noise of std s, e.g. noise0.1; for the
near-deterministic MIP / regression policies this tests whether deployment-time stochasticity alone helps).
If success holds with zero / mean, the spread of the deployed policy is not what wins.
One CSV row per (run, checkpoint step, mode) with the success rate over num_episodes.

    python analysis/eval_sampling.py --runs '/vol/exp/fql/midway/scene-play-singletask-v0/flow/sd000*' --out out.csv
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
p.add_argument('--modes', default='stochastic,zero,mean')
p.add_argument('--num_episodes', type=int, default=50)
p.add_argument('--n_noise', type=int, default=32)
p.add_argument('--out', required=True)
args = p.parse_args()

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
    """Stands in for the agent in evaluate(): same sample_actions signature, fixed noise strategy."""

    def __init__(self, agent, mode, n_noise):
        self.agent, self.mode, self.n_noise = agent, mode, n_noise

    def sample_actions(self, observations, seed=None, temperature=0.0):
        obs = jnp.asarray(observations)
        shape = (*obs.shape[:-1], self.agent.config['action_dim'])
        if self.mode == 'stochastic':
            a = onestep(self.agent, obs, jax.random.normal(seed, shape))
        elif self.mode == 'zero':
            a = onestep(self.agent, obs, jnp.zeros(shape))
        elif self.mode == 'mean':
            z = jax.random.normal(seed, (self.n_noise, *shape))
            a = onestep(self.agent, jnp.broadcast_to(obs, (self.n_noise, *obs.shape)), z).mean(0)
        elif self.mode.startswith('noise'):
            z_seed, eps_seed = jax.random.split(seed)
            a = onestep(self.agent, obs, jax.random.normal(z_seed, shape))
            a = a + float(self.mode[len('noise') :]) * jax.random.normal(eps_seed, shape)
        else:
            raise ValueError(self.mode)
        return jnp.clip(a, -1, 1)


rows = []
for env_name, env_runs in by_env.items():
    _, eval_env, train, _ = make_env_and_datasets(env_name)
    ex_obs, ex_act = train['observations'][:1], train['actions'][:1]
    for d, flags in env_runs:
        config = ml_collections.ConfigDict(flags['agent'])
        agent = agents[config['agent_name']].create(flags['seed'], ex_obs, ex_act, config)
        for step in args.steps.split(','):
            if not os.path.exists(f'{d}/params_{step}.pkl'):
                continue
            agent = restore_agent(agent, d, step)
            for mode in args.modes.split(','):
                stats, _, _ = evaluate(
                    Sampler(agent, mode, args.n_noise), eval_env, num_eval_episodes=args.num_episodes
                )
                rows.append(
                    {
                        'env': env_name, 'prior': config['prior'], 'alpha': config['alpha'], 'seed': flags['seed'],
                        'step': int(step), 'mode': mode, 'episodes': args.num_episodes,
                        'success': float(stats['success']), 'episode_return': float(stats.get('episode.return', np.nan)),
                        'run': d,
                    }
                )  # fmt: skip
                print(rows[-1], flush=True)

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f'wrote {len(rows)} rows to {args.out}')
