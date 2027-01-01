"""Helpers shared by the compute scripts (action_support, eval_sampling, stuck, q_accuracy, multimodality, stall_sites)."""

import csv
import glob
import json
import os

import jax
import jax.numpy as jnp
import ml_collections
import numpy as np


def runs_by_env(patterns):
    """{env_name: [(run_dir, flags)]} for every run dir matching the globs (each holds flags.json)."""
    by_env = {}
    for d in sorted(d for pat in patterns for d in glob.glob(pat)):
        with open(f'{d}/flags.json') as f:
            flags = json.load(f)
        by_env.setdefault(flags['env_name'], []).append((d, flags))
    return by_env


def checkpoints(d, flags, ex_obs, ex_act, steps):
    """Yield (step, config, agent) for each of the comma-separated steps that run d saved a checkpoint for."""
    # Imported here so the dataset-only scripts (multimodality, stall_sites) do not need the agent code.
    from agents import agents
    from utils.flax_utils import restore_agent

    config = ml_collections.ConfigDict(flags['agent'])
    agent = agents[config['agent_name']].create(flags['seed'], ex_obs, ex_act, config)
    for step in steps.split(','):
        if os.path.exists(f'{d}/params_{step}.pkl'):
            agent = restore_agent(agent, d, step)
            yield step, config, agent


def knn(train_obs, query_obs, k, chunk=50_000):
    """Indices of and squared standardized distances to the k nearest training states, brute force in chunks.

    Squared, so each caller takes the sqrt where it always did (numpy or on device: they round differently)."""
    obs = jnp.asarray(train_obs)
    mu, sd = obs.mean(0), obs.std(0) + 1e-6
    q = (jnp.asarray(query_obs) - mu) / sd
    best_d, best_i = None, None
    for start in range(0, obs.shape[0], chunk):
        c = (obs[start : start + chunk] - mu) / sd
        d = (q**2).sum(1)[:, None] - 2 * q @ c.T + (c**2).sum(1)[None]
        neg, idx = jax.lax.top_k(-d, k)
        idx = idx + start
        if best_d is not None:
            neg, j = jax.lax.top_k(jnp.concatenate([best_d, neg], 1), k)
            idx = jnp.take_along_axis(jnp.concatenate([best_i, idx], 1), j, 1)
        best_d, best_i = neg, idx
    return np.asarray(best_i), np.maximum(-np.asarray(best_d), 0)


def centroid_gap(acts, eps=1e-8):
    """Per-state centroid gap of (n, k, adim) actions: distance from their mean to the nearest of them, over the mean
    nearest-neighbor distance among them (~1 or below: unimodal; well above 1: the mean sits between clusters)."""
    to_nearest = np.linalg.norm(acts - acts.mean(1, keepdims=True), axis=-1).min(1)
    pair = np.linalg.norm(acts[:, :, None] - acts[:, None], axis=-1)
    np.einsum('nii->ni', pair)[:] = np.inf
    return to_nearest / (pair.min(2).mean(1) + eps)


@jax.jit
def onestep(agent, observations, noises):
    return agent.network.select('actor_onestep_flow')(observations, noises)


def sample_onestep(agent, mode, observations, seed):
    """One-step policy action (unclipped) under a noise mode: stochastic (z ~ N(0, I), FQL's default), zero (z = 0),
    or noise<s> (stochastic z plus Gaussian action noise of std s)."""
    obs = jnp.asarray(observations)
    shape = (*obs.shape[:-1], agent.config['action_dim'])
    if mode == 'stochastic':
        return onestep(agent, obs, jax.random.normal(seed, shape))
    if mode == 'zero':
        return onestep(agent, obs, jnp.zeros(shape))
    if mode.startswith('noise'):
        z_seed, eps_seed = jax.random.split(seed)
        a = onestep(agent, obs, jax.random.normal(z_seed, shape))
        return a + float(mode[len('noise') :]) * jax.random.normal(eps_seed, shape)
    raise ValueError(mode)


def write_rows(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
