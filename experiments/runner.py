"""Runs one load on an already wrapped environment, identically for every simulator."""

import numpy as np

from experiments.experiment_setting import N_STEPS
from experiments.measure import FpsRecorder, run_learning, run_noop_loop

LOADS = ["simulation", "render", "ppo", "render_ppo", "sbx-ppo", "render_sbx-ppo"]
# MultiDiscrete no-op: no keys pressed, camera bins centred.
NOOP = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 12, 12]])


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def record_video(env, name: str):
    from stable_baselines3.common.vec_env import VecVideoRecorder

    return VecVideoRecorder(
        env,
        f"videos/{name}",
        record_video_trigger=lambda x: x % 2000 == 0,
        video_length=2000,
    )


def run_load(args, env, load: str, recorder: FpsRecorder, video_name: str) -> None:
    """`env` is a VecEnv; it is closed here."""
    if load.startswith("render"):
        env = record_video(env, video_name)
    try:
        if load in ("simulation", "render"):
            run_noop_loop(env, NOOP, recorder, args.warmup, args.max_steps)
            return

        callbacks = []
        tensorboard_log = None
        if recorder.wandb_run is not None:
            from wandb.integration.sb3 import WandbCallback

            callbacks.append(WandbCallback(verbose=2))
            tensorboard_log = f"runs/{recorder.wandb_run.id}"

        if "sbx" in load:
            from sbx import PPO
        else:
            from stable_baselines3 import PPO
        from stable_baselines3.common.utils import set_random_seed

        # Not PPO(seed=...): that would also reseed the environment's world.
        set_random_seed(args.seed)
        model = PPO(
            "CnnPolicy",
            env,
            verbose=1,
            device=args.device,
            tensorboard_log=tensorboard_log,
            gae_lambda=0.99,
            ent_coef=0.005,
            n_steps=N_STEPS,
        )
        run_learning(model, recorder, args.warmup, args.max_steps, callbacks)
    finally:
        env.close()
