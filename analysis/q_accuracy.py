"""Critic accuracy over training: does Q drift away from the deployed policy's actual return? (scene-decline follow-up)

For each checkpoint, roll out the one-step policy as deployed (z ~ N(0, I), the same sampler the critic's TD target
uses) and compare, at every scored step t, the critic's Q(s_t, a_t) with the discounted Monte Carlo return
G_t = sum_k discount^k r_{t+k} of that rollout. Steps within `horizon` steps of a time-limit truncation are not scored
(G_t would miss the bootstrapped tail); episodes that end in success terminate, so all their steps are scored.
One CSV row per (run, checkpoint step):
  success                      success rate over num_episodes
  q_mean / q_min_mean          mean over scored steps of the critic ensemble's mean / min
  mc_mean                      mean of G_t over the same steps
  bias / bias_min              mean of Q - G_t with the ensemble mean / min (> 0: overestimation)
  corr                         correlation of Q (ensemble mean) with G_t across scored steps

    python analysis/q_accuracy.py --runs '/vol/exp/fql/midway/scene-play-singletask-v0/mip/sd*' --out out.csv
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
p.add_argument('--num_episodes', type=int, default=20)
p.add_argument('--horizon', type=int, default=300, help='skip steps this close to a time-limit truncation')
p.add_argument('--out', required=True)
args = p.parse_args()

runs = sorted(d for pat in args.runs for d in glob.glob(pat))
by_env = {}
for d in runs:
    with open(f'{d}/flags.json') as f:
        flags = json.load(f)
    by_env.setdefault(flags['env_name'], []).append((d, flags))


@jax.jit
def critic(agent, observations, actions):
    return agent.network.select('critic')(observations, actions=actions)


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
            stats, trajs, _ = evaluate(agent, eval_env, num_eval_episodes=args.num_episodes)
            q_all, q_min_all, g_all = [], [], []
            for traj in trajs:
                obs, acts = np.asarray(traj['observation']), np.asarray(traj['action'])
                rewards = np.asarray(traj['reward'], dtype=np.float64)
                g = np.zeros(len(rewards))
                acc = 0.0
                for t in reversed(range(len(rewards))):
                    acc = rewards[t] + config['discount'] * acc
                    g[t] = acc
                terminated = bool(traj['info'][-1]['success'])
                n = len(rewards) if terminated else max(len(rewards) - args.horizon, 0)
                if n == 0:
                    continue
                qs = np.asarray(critic(agent, jnp.asarray(obs[:n]), jnp.asarray(acts[:n])))
                q_all.append(qs.mean(0))
                q_min_all.append(qs.min(0))
                g_all.append(g[:n])
            q, q_min, g = np.concatenate(q_all), np.concatenate(q_min_all), np.concatenate(g_all)
            rows.append(
                {
                    'env': env_name, 'prior': config['prior'], 'alpha': config['alpha'], 'seed': flags['seed'],
                    'step': int(step), 'episodes': args.num_episodes, 'success': float(stats['success']),
                    'scored_steps': len(g), 'q_mean': float(q.mean()), 'q_min_mean': float(q_min.mean()),
                    'mc_mean': float(g.mean()), 'bias': float((q - g).mean()), 'bias_min': float((q_min - g).mean()),
                    'corr': float(np.corrcoef(q, g)[0, 1]), 'run': d,
                }
            )  # fmt: skip
            print(rows[-1], flush=True)

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f'wrote {len(rows)} rows to {args.out}')
