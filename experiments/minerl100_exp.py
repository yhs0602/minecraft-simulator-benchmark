import argparse
import platform
from typing import List

import gym
import minerl  # noqa
import minerl.herobraine.hero.handlers as handlers
from minerl.herobraine.env_specs.human_controls import SimpleHumanEmbodimentEnvSpec
from minerl.herobraine.hero.handler import Handler
from stable_baselines3.common.vec_env import DummyVecEnv

from experiments.experiment_setting import DAY_TIME, STARTS
from experiments.measure import FpsRecorder, add_common_args, parse_size, start_wandb
from experiments.minerl_tree_wrapper import MineRLTreeWrapper
from experiments.runner import LOADS, default_device, run_load


# https://minerl.readthedocs.io/en/v0.4.4/tutorials/custom_environments.html
class MLGWB(SimpleHumanEmbodimentEnvSpec):
    def __init__(self, width, height, max_episode_steps, *args, **kwargs):
        if "name" not in kwargs:
            kwargs["name"] = "MLGWB-v0"

        kwargs["resolution"] = (width, height)

        super().__init__(
            *args,
            max_episode_steps=max_episode_steps,
            reward_threshold=100.0,
            **kwargs,
        )

    def create_agent_handlers(self) -> List[Handler]:
        return []

    def create_agent_start(self) -> List[Handler]:
        return super().create_agent_start() + [
            handlers.AgentStartPlacement(*STARTS["1.16.5"])
        ]

    def create_rewardables(self) -> List[Handler]:
        return []

    def create_server_quit_producers(self):
        return [handlers.ServerQuitWhenAnyAgentFinishes()]

    def create_server_decorators(self) -> List[Handler]:
        return []

    # the episode can terminate when this is True
    def determine_success_from_rewards(self, rewards: list) -> bool:
        return False

    def is_from_folder(self, folder: str) -> bool:
        return folder == "mlgwb"

    def get_docstring(self):
        return "MLGWB_DOC"

    def create_server_initial_conditions(self) -> List[Handler]:
        # Daytime with the clock stopped, as in the CraftGround experiment
        return [handlers.TimeInitialCondition(False, DAY_TIME)]

    def create_server_world_generators(self) -> List[Handler]:
        return [handlers.DefaultWorldGenerator(force_reset=False)]


def make_minerl_env(width: int, height: int, max_episode_steps: int, world_seed: int):
    spec = MLGWB(width=width, height=height, max_episode_steps=max_episode_steps)
    spec.register()
    env = gym.make("MLGWB-v0")
    env.seed(world_seed)
    env.render_mode = "rgb_array"
    return env


def main():
    parser = argparse.ArgumentParser(description="MineRL 1.0 performance experiment.")
    parser.add_argument("--load", choices=LOADS, required=True)
    add_common_args(parser)
    args = parser.parse_args()
    if args.device is None:
        args.device = default_device()

    width, height = parse_size(args.image_width)
    if "sbx" in args.load and args.device == "cpu":
        import jax

        jax.config.update("jax_platform_name", "cpu")

    apple = "apple-" if platform.system() == "Darwin" else ""
    group = f"v4-minerl100-{apple}{width}-{height}-{args.load}"
    run = start_wandb(args, group)
    recorder = FpsRecorder(
        args,
        {
            "simulator": "minerl",
            "mc_version": "1.16.5",
            "mode": "raw",
            "width": width,
            "height": height,
            "load": args.load,
            "device": args.device,
        },
        run,
    )
    try:
        base_env = make_minerl_env(
            width,
            height,
            # Longer than the experiment, including PPO's rounding up to a rollout
            max_episode_steps=args.warmup + args.max_steps + 100_000,
            world_seed=args.world_seed,
        )
        base_env = MineRLTreeWrapper(base_env)
        env = DummyVecEnv([lambda: base_env])
        env.render_mode = "rgb_array"
        run_load(args, env, args.load, recorder, group)
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
