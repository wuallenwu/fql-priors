"""FQL with a configurable behavior prior: flow (FQL default), MIP, or regression.

Copy of agents/fql.py; only the prior's training loss (actor_loss), its sampler
(compute_flow_actions), the spread metrics, and get_config differ. All priors use the
same ActorVectorField network. For flow its output is a velocity; for MIP and regression
its output is the action itself. MIP follows Pan et al. (2025), Eq. 4.4, with t* = mip_t.
Loss convention for every prior: jnp.mean over all elements (FQL style).
"""

import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, Value


class FQLPriorAgent(flax.struct.PyTreeNode):
    """FQL agent with a configurable behavior prior."""

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def critic_loss(self, batch, grad_params, rng):
        """Compute the FQL critic loss."""
        rng, sample_rng = jax.random.split(rng)
        next_actions = self.sample_actions(batch['next_observations'], seed=sample_rng)
        next_actions = jnp.clip(next_actions, -1, 1)

        next_qs = self.network.select('target_critic')(batch['next_observations'], actions=next_actions)
        if self.config['q_agg'] == 'min':
            next_q = next_qs.min(axis=0)
        else:
            next_q = next_qs.mean(axis=0)

        target_q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_q

        q = self.network.select('critic')(batch['observations'], actions=batch['actions'], params=grad_params)
        critic_loss = jnp.square(q - target_q).mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }

    def actor_loss(self, batch, grad_params, rng):
        """Compute the FQL actor loss."""
        batch_size, action_dim = batch['actions'].shape
        rng, x_rng, t_rng = jax.random.split(rng, 3)

        # Prior (BC) loss.
        prior = self.network.select('actor_bc_flow')
        x_1 = batch['actions']
        if self.config['prior'] == 'flow':
            x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
            t = jax.random.uniform(t_rng, (batch_size, 1))
            x_t = (1 - t) * x_0 + t * x_1
            vel = x_1 - x_0

            pred = prior(batch['observations'], x_t, t, params=grad_params)
            bc_flow_loss = jnp.mean((pred - vel) ** 2)
        else:
            # Regression term, shared by MIP and regression: zero action in, t = 0, predict a.
            zeros = jnp.zeros((batch_size, action_dim))
            pred_0 = prior(batch['observations'], zeros, jnp.zeros((batch_size, 1)), params=grad_params)
            bc_flow_loss = jnp.mean((pred_0 - x_1) ** 2)
            if self.config['prior'] == 'mip':
                # Second MIP term: denoise the interpolant I_t* = t* a + (1 - t*) z back to a.
                t_star = self.config['mip_t']
                z = jax.random.normal(x_rng, (batch_size, action_dim))
                x_t = t_star * x_1 + (1 - t_star) * z
                pred_1 = prior(batch['observations'], x_t, jnp.full((batch_size, 1), t_star), params=grad_params)
                bc_flow_loss = bc_flow_loss + jnp.mean((pred_1 - x_1) ** 2)

        # Distillation loss. distill_z='zero' distills toward the prior's z=0 output only (one target per
        # state, like MIP / regression), so the one-step policy is also trained and deployed at z=0.
        rng, noise_rng = jax.random.split(rng)
        noises = jax.random.normal(noise_rng, (batch_size, action_dim))
        if self.config.get('distill_z', 'random') == 'zero':
            noises = jnp.zeros_like(noises)
        target_flow_actions = self.compute_flow_actions(batch['observations'], noises=noises)
        actor_actions = self.network.select('actor_onestep_flow')(batch['observations'], noises, params=grad_params)
        distill_loss = jnp.mean((actor_actions - target_flow_actions) ** 2)

        # Q loss.
        actor_actions = jnp.clip(actor_actions, -1, 1)
        qs = self.network.select('critic')(batch['observations'], actions=actor_actions)
        q = jnp.mean(qs, axis=0)

        q_loss = -q.mean()
        if self.config['normalize_q_loss']:
            lam = jax.lax.stop_gradient(1 / jnp.abs(q).mean())
            q_loss = lam * q_loss

        # Total loss.
        actor_loss = bc_flow_loss + self.config['alpha'] * distill_loss + q_loss

        # Additional metrics for logging.
        rng, spread_rng = jax.random.split(rng)
        actions = self.sample_actions(batch['observations'], seed=rng)
        mse = jnp.mean((actions - batch['actions']) ** 2)

        # Spread (std across noise samples at fixed observations) of the prior and the one-step policy.
        # Deterministic priors (MIP, regression) should give ~0 and pull the one-step policy toward ~0 too.
        spread_obs = batch['observations'][:16]
        spread_noises = jax.random.normal(spread_rng, (8, *spread_obs.shape[:-1], action_dim))
        prior_actions = jax.vmap(lambda n: self.compute_flow_actions(spread_obs, noises=n))(spread_noises)
        onestep_actions = jax.vmap(lambda n: self.network.select('actor_onestep_flow')(spread_obs, n))(spread_noises)
        prior_spread = jnp.std(prior_actions, axis=0).mean()
        onestep_spread = jnp.std(jnp.clip(onestep_actions, -1, 1), axis=0).mean()

        return actor_loss, {
            'actor_loss': actor_loss,
            'bc_flow_loss': bc_flow_loss,
            'distill_loss': distill_loss,
            'q_loss': q_loss,
            'q': q.mean(),
            'mse': mse,
            'prior_spread': prior_spread,
            'onestep_spread': onestep_spread,
        }

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, actor_rng, critic_rng = jax.random.split(rng, 3)

        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = critic_loss + actor_loss
        return loss, info

    def target_update(self, network, module_name):
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        if self.config.get('freeze_critic', False):
            # Keep the (restored) critic and its target fixed; only the prior and the one-step policy train.
            new_network.params['modules_critic'] = self.network.params['modules_critic']
        else:
            self.target_update(new_network, 'critic')

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(
        self,
        observations,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the one-step policy."""
        action_seed, noise_seed = jax.random.split(seed)
        noises = jax.random.normal(
            action_seed,
            (
                *observations.shape[: -len(self.config['ob_dims'])],
                self.config['action_dim'],
            ),
        )
        if self.config.get('distill_z', 'random') == 'zero':
            noises = jnp.zeros_like(noises)
        actions = self.network.select('actor_onestep_flow')(observations, noises)
        actions = jnp.clip(actions, -1, 1)
        return actions

    @jax.jit
    def compute_flow_actions(
        self,
        observations,
        noises,
    ):
        """Compute actions from the prior (flow: Euler method; MIP / regression: deterministic, noises ignored)."""
        if self.config['encoder'] is not None:
            observations = self.network.select('actor_bc_flow_encoder')(observations)
        prior = self.network.select('actor_bc_flow')
        t_shape = (*observations.shape[:-1], 1)
        if self.config['prior'] == 'flow':
            actions = noises
            # Euler method.
            for i in range(self.config['flow_steps']):
                t = jnp.full(t_shape, i / self.config['flow_steps'])
                vels = prior(observations, actions, t, is_encoded=True)
                actions = actions + vels / self.config['flow_steps']
        else:
            actions = prior(observations, jnp.zeros_like(noises), jnp.zeros(t_shape), is_encoded=True)
            if self.config['prior'] == 'mip':
                t_star = self.config['mip_t']
                # Stochastic MIP (Much Ado's two-step variant): feed the second step the interpolant
                # t* a0 + (1 - t*) z it was trained on, with fresh noise z, instead of t* a0.
                # .get: checkpoints saved before this option existed have no such key in their config.
                x_t = t_star * actions + ((1 - t_star) * noises if self.config.get('mip_sample_noise', False) else 0.0)
                actions = prior(observations, x_t, jnp.full(t_shape, t_star), is_encoded=True)
                # Spread-matched MIP: Gaussian noise of a fixed std on the sampler's output, so the prior (and
                # the one-step policy distilled at the same z) has exactly this spread; set to flow's measured spread.
                actions = actions + self.config.get('mip_noise_std', 0.0) * noises
        actions = jnp.clip(actions, -1, 1)
        return actions

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_times = ex_actions[..., :1]
        ob_dims = ex_observations.shape[1:]
        action_dim = ex_actions.shape[-1]

        # Define encoders.
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['critic'] = encoder_module()
            encoders['actor_bc_flow'] = encoder_module()
            encoders['actor_onestep_flow'] = encoder_module()

        # Define networks.
        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=2,
            encoder=encoders.get('critic'),
        )
        actor_bc_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            encoder=encoders.get('actor_bc_flow'),
        )
        actor_onestep_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            encoder=encoders.get('actor_onestep_flow'),
        )

        network_info = dict(
            critic=(critic_def, (ex_observations, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_actions)),
            actor_bc_flow=(actor_bc_flow_def, (ex_observations, ex_actions, ex_times)),
            actor_onestep_flow=(actor_onestep_flow_def, (ex_observations, ex_actions)),
        )
        if encoders.get('actor_bc_flow') is not None:
            # Add actor_bc_flow_encoder to ModuleDict to make it separately callable.
            network_info['actor_bc_flow_encoder'] = (encoders.get('actor_bc_flow'), (ex_observations,))
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network.params
        params['modules_target_critic'] = params['modules_critic']

        config['ob_dims'] = ob_dims
        config['action_dim'] = action_dim
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='fql_prior',  # Agent name.
            ob_dims=ml_collections.config_dict.placeholder(list),  # Observation dimensions (will be set automatically).
            action_dim=ml_collections.config_dict.placeholder(int),  # Action dimension (will be set automatically).
            lr=3e-4,  # Learning rate.
            batch_size=256,  # Batch size.
            actor_hidden_dims=(512, 512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512, 512),  # Value network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization.
            actor_layer_norm=False,  # Whether to use layer normalization for the actor.
            discount=0.99,  # Discount factor.
            tau=0.005,  # Target network update rate.
            q_agg='mean',  # Aggregation method for target Q values.
            alpha=10.0,  # BC coefficient (need to be tuned for each environment).
            flow_steps=10,  # Number of flow steps.
            prior='flow',  # Behavior prior: 'flow', 'mip', or 'regression'.
            mip_t=0.9,  # MIP's t* (second-step time).
            # The four options below were added mid-project; the agent reads them with .get(key, default) because
            # configs restored from older checkpoints' flags.json lack them. Keep the .get calls.
            mip_sample_noise=False,  # MIP sampler: add (1 - t*) z to the second step's input (stochastic MIP).
            mip_noise_std=0.0,  # MIP sampler: std of Gaussian noise added to the output (spread-matched MIP).
            distill_z='random',  # Noise for distillation / deployment: 'random' (FQL default) or 'zero'.
            freeze_critic=False,  # Do not update the critic or its target (with --restore_path: critic-drift test).
            normalize_q_loss=False,  # Whether to normalize the Q loss.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
        )
    )
    return config
