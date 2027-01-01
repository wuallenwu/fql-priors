"""Run FQL training on Modal.

Single run:
    modal run modal_app.py::main --env-name cube-single-play-singletask-v0 \
        --flags "--offline_steps=20000 --eval_interval=10000 --agent.alpha=300"

Batch (one container per env x prior x seed, in parallel; --detach keeps them alive after this exits):
    modal run --detach modal_app.py::batch --envs cube-single-play-singletask-v0 \
        --priors flow,mip,regression --seeds 0,1 --run-group midway

wandb: set USE_WANDB=1 locally to attach the "wandb" Modal secret (online logging);
otherwise runs log to wandb offline inside /vol/exp.
"""

import os
import shlex
import subprocess
import time

import modal

REPO = '/root/fql'
VOL = '/vol'

image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('libegl1', 'libgl1')
    .pip_install_from_requirements('requirements-modal.txt')
    .env({'MUJOCO_GL': 'egl', 'XLA_PYTHON_CLIENT_PREALLOCATE': 'false'})
    # Code only: local results/ (GBs of fetched checkpoints), poster/ and assets/ are never read on Modal.
    .add_local_dir(
        '.',
        REPO,
        ignore=[
            '.git',
            'exp',
            'wandb',
            '.venv',
            '**/__pycache__',
            'results',
            'poster',
            'assets',
        ],
    )
)
volume = modal.Volume.from_name('fql-priors', create_if_missing=True)
secrets = [modal.Secret.from_name('wandb')] if os.environ.get('USE_WANDB') else []

app = modal.App('fql-priors', image=image)

# main.py hardcodes wandb.init(mode='online'), which beats WANDB_MODE, so force the mode here.
# shortcut: monkeypatch until main.py gets a --wandb_mode flag (commit 4).
# FQL also tags each run with its run_group; wandb caps tags at 64 chars and batch groups
# (<group>/<env>/<prior>/alpha<a>) can exceed that, so keep the tag's last 64 chars.
SHIM = (
    "import os, runpy, sys, jax, wandb; print('jax devices:', jax.devices(), flush=True); _init = wandb.init; "
    "wandb.init = lambda **k: _init(**{**k, 'mode': os.environ['WANDB_MODE'], "
    "'tags': [t[-64:] for t in (k.get('tags') or [])]}); "
    "sys.argv[0] = 'main.py'; runpy.run_path('main.py', run_name='__main__')"
)


def _link_ogbench():
    # Cache OGBench datasets on the volume (ogbench downloads to ~/.ogbench/data).
    os.makedirs(f'{VOL}/ogbench', exist_ok=True)
    link = os.path.expanduser('~/.ogbench')
    if not os.path.lexists(link):
        os.symlink(f'{VOL}/ogbench', link)


@app.function(gpu='A10G', timeout=12 * 3600, volumes={VOL: volume}, secrets=secrets)
def train(env_name: str, seed: int = 0, extra_flags: list[str] = ()):
    _link_ogbench()
    env = dict(os.environ, WANDB_MODE='online' if os.environ.get('WANDB_API_KEY') else 'offline')
    cmd = ['python', '-c', SHIM, f'--env_name={env_name}', f'--seed={seed}', f'--save_dir={VOL}/exp', *extra_flags]
    print(' '.join(shlex.quote(c) for c in cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=REPO, env=env)
    try:
        while proc.poll() is None:
            time.sleep(300)
            volume.commit()  # make train.csv / eval.csv / checkpoints visible while the run is in progress
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    finally:
        volume.commit()  # keep partial logs/checkpoints even if the run fails


@app.local_entrypoint()
def main(env_name: str = 'cube-single-play-singletask-v0', seed: int = 0, flags: str = ''):
    train.remote(env_name, seed, shlex.split(flags))


# FQL's published flags per env (github.com/seohongpark/fql README).
PUBLISHED_FLAGS = {
    'cube-single-play-singletask-v0': '--agent.alpha=300',
    'scene-play-singletask-v0': '--agent.alpha=300',
    'antmaze-large-navigate-singletask-v0': '--agent.q_agg=min --agent.alpha=10',
    # Not in FQL's paper; antmaze's navigation flags borrowed as a starting point (see EXPERIMENTS.md).
    'pointmaze-medium-navigate-singletask-v0': '--agent.q_agg=min --agent.alpha=10',
    'pointmaze-large-navigate-singletask-v0': '--agent.q_agg=min --agent.alpha=10',
    'puzzle-4x4-play-singletask-v0': '--agent.alpha=1000',
    'puzzle-4x4-play-singletask-task1-v0': '--agent.alpha=1000',  # FQL uses one alpha per env, all tasks
}


@app.local_entrypoint()
def batch(
    envs: str,
    priors: str = 'flow,mip,regression',
    seeds: str = '0',
    run_group: str = 'midway',
    flags: str = '--offline_steps=1000000 --eval_interval=50000 --save_interval=100000',
    alphas: str = '',
):
    """Spawn one train() per env x prior x seed (x alpha).

    alphas: optional comma-separated list that replaces each env's published alpha and adds an
    alpha<a> directory level to the run path (for sweeps). Empty = published alpha, no extra level.
    """
    for env_name in envs.split(','):
        for prior in priors.split(','):
            for alpha in alphas.split(',') if alphas else [None]:
                group = f'{run_group}/{env_name}/{prior}' + (f'/alpha{alpha}' if alpha else '')
                env_flags = shlex.split(PUBLISHED_FLAGS[env_name])
                if alpha:
                    env_flags = [f for f in env_flags if not f.startswith('--agent.alpha=')] + [
                        f'--agent.alpha={alpha}'
                    ]
                for seed in seeds.split(','):
                    run_flags = [
                        '--agent=agents/fql_prior.py',
                        f'--agent.prior={prior}',
                        f'--run_group={group}',  # -> /vol/exp/fql/<group>/sd<seed>_<time>/
                        *env_flags,
                        *shlex.split(flags),
                    ]
                    train.spawn(env_name, int(seed), run_flags)
                    print(f'spawned {env_name} prior={prior} alpha={alpha or "published"} seed={seed}')


@app.function(gpu='A10G', timeout=2 * 3600, volumes={VOL: volume})
def analyze(script: str, script_args: list[str]):
    _link_ogbench()
    try:
        subprocess.run(['python', script, *script_args], cwd=REPO, check=True, env=dict(os.environ, PYTHONPATH=REPO))
    finally:
        volume.commit()


@app.local_entrypoint()
def action_support(args: str):
    """modal run modal_app.py::action_support --args "--runs '/vol/exp/fql/midway/<env>/*/sd*' --out /vol/analysis/x.csv"."""
    analyze.remote('analysis/action_support.py', shlex.split(args))


@app.local_entrypoint()
def stuck(args: str):
    """modal run modal_app.py::stuck --args "--runs '/vol/exp/fql/midway/<env>/mip/sd*' --modes stochastic,noise0.1 --out /vol/analysis/x.csv"."""
    analyze.remote('analysis/stuck.py', shlex.split(args))


@app.local_entrypoint()
def eval_sampling(args: str):
    """modal run modal_app.py::eval_sampling --args "--runs '/vol/exp/fql/midway/<env>/flow/sd*' --out /vol/analysis/x.csv"."""
    analyze.remote('analysis/eval_sampling.py', shlex.split(args))


@app.local_entrypoint()
def multimodality(args: str):
    """modal run modal_app.py::multimodality --args "--data /vol/ogbench/data --download --names <ds> --out /vol/analysis/x"."""
    analyze.remote('analysis/multimodality.py', shlex.split(args))


@app.local_entrypoint()
def q_accuracy(args: str):
    """modal run modal_app.py::q_accuracy --args "--runs '/vol/exp/fql/midway/<env>/*/sd*' --out /vol/analysis/x.csv"."""
    analyze.remote('analysis/q_accuracy.py', shlex.split(args))


@app.local_entrypoint()
def stall_sites(args: str):
    """modal run modal_app.py::stall_sites --args "--csvs '/vol/analysis/x_*.csv' --dataset <ds> --data /vol/ogbench/data --out /vol/analysis/y"."""
    analyze.remote('analysis/stall_sites.py', shlex.split(args))


@app.local_entrypoint()
def d4rl_to_npz(args: str):
    """modal run modal_app.py::d4rl_to_npz --args "--data /vol/d4rl --names pen-cloned-v1 kitchen-mixed-v0"."""
    analyze.remote('analysis/d4rl_to_npz.py', shlex.split(args))


@app.local_entrypoint()
def robomimic_to_npz(args: str):
    """modal run modal_app.py::robomimic_to_npz --args "--data /vol/robomimic --names lift-ph lift-mh"."""
    analyze.remote('analysis/robomimic_to_npz.py', shlex.split(args))
